import type { HermesSelectPathsOptions, HermesStagedUpload } from '@/global'
import { translateNow } from '@/i18n'
import { blobToDataUrl } from '@/lib/base64'
import { browserApi, type BrowserBootstrap, browserFetch, endpointUrl } from '@/lib/browser-transport'
import { bufferedClip, droppedMediaKind } from '@/lib/media-attachments'
import { notify, readableError } from '@/store/notifications'

const STAGED_UPLOAD_CACHE_LIMIT = 256

/** The largest file the browser stages on the host via streaming multipart upload (/api/chat/file-upload).
 *  Mirrors WEBAPP_ATTACHMENT_MAX_BYTES (hermes_constants.py). */
export const BROWSER_UPLOAD_MAX_BYTES = 3 * 1024 * 1024 * 1024

/** Media clips up to 64 MiB use /api/chat/media-upload for inline transcription/preview; larger
 *  video/audio files stream through /api/chat/file-upload so the browser never base64-encodes gigabytes. */
const BROWSER_MEDIA_INLINE_MAX_BYTES = 64 * 1024 * 1024

const IMAGE_MIME_BY_EXTENSION: Record<string, string> = {
  '.bmp': 'image/bmp',
  '.gif': 'image/gif',
  '.jpeg': 'image/jpeg',
  '.jpg': 'image/jpeg',
  '.png': 'image/png',
  '.tif': 'image/tiff',
  '.tiff': 'image/tiff',
  '.webp': 'image/webp'
}

// Image types the composer attaches but the browser cannot stage: /api/chat/image-upload
// takes only the raster formats it can sniff, and the send reads an image chip
// back from that host path. A blob: URL here would become a chip whose Send fails.
const UNSENDABLE_IMAGE_EXTENSIONS = new Set(['.ico', '.svg'])

export const IMAGE_EXTENSION_BY_MIME: Record<string, string> = Object.fromEntries(
  Object.entries(IMAGE_MIME_BY_EXTENSION).map(([extension, mime]) => [mime, extension])
)

function normalizedExtension(value: string): string {
  const clean = String(value || '').trim().toLowerCase()

  if (!clean) {return ''}

  return clean.startsWith('.') ? clean : `.${clean}`
}

// Chips retain their own descriptors. Bound the string-path compatibility
// caches without consuming lookups shared by multiple attachment occurrences.
function rememberBounded<K, V>(cache: Map<K, V>, key: K, value: V): void {
  cache.set(key, value)

  if (cache.size > STAGED_UPLOAD_CACHE_LIMIT) {
    const oldest = cache.keys().next().value

    if (oldest !== undefined) {
      cache.delete(oldest)
    }
  }
}

// Keep HTML as inert attribute data until the external loader sends it to the preview
// route. A blob/srcdoc would inherit the app CSP; a data URL hits Chromium's 2 MiB
// navigation limit. The preview's inner srcdoc needs an explicit base for #anchors.
// Insert it inside the authored head (or after the doctype) to retain attributes and mode.
const SRCDOC_BASE = '<base href="about:srcdoc">'
const LEADING_DOCTYPE = /^\s*<!doctype[^>]*>/i
const BASE_ELEMENT = /<base[\s/>]/i
const START_TAG_REST = String.raw`(?=[\s/>])(?:"[^"]*"|'[^']*'|[^'">])*>`
const HEAD_START = new RegExp(`<head${START_TAG_REST}`, 'i')
const HTML_START = new RegExp(`<html${START_TAG_REST}`, 'i')

function withSrcdocBase(page: string): string {
  if (BASE_ELEMENT.test(page)) {
    return page
  }

  const anchor = HEAD_START.exec(page) ?? HTML_START.exec(page) ?? LEADING_DOCTYPE.exec(page)
  const at = anchor ? anchor.index + anchor[0].length : 0

  return page.slice(0, at) + SRCDOC_BASE + page.slice(at)
}

function sandboxedHtmlBlob(bytes: Uint8Array, assetsBasePath: string): Blob {
  const srcdoc = withSrcdocBase(new TextDecoder('utf-8').decode(bytes))
    .replace(/&/g, '&amp;')
    .replace(/"/g, '&quot;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')

  const wrapper = [
    '<!doctype html>',
    '<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">',
    '<style>html,body,iframe{box-sizing:border-box;width:100%;height:100%;margin:0;border:0}</style>',
    '</head><body>',
    `<iframe sandbox="allow-scripts" referrerpolicy="no-referrer" data-preview-html="${srcdoc}" src="${endpointUrl('/assets/webapp-preview.html', assetsBasePath).href}"></iframe>`,
    `<script src="${endpointUrl('/assets/webapp-preview.js', assetsBasePath).href}"></script>`,
    '</body></html>'
  ].join('')

  return new Blob([wrapper], { type: 'text/html;charset=utf-8' })
}

interface StageResponse {
  detail?: unknown
  mime_type?: string
  path?: string
  staged_upload?: HermesStagedUpload
}

/** A proxy's own error page (nginx's 413, a 502/504) is HTML, not the server's JSON. */
function stageResponse(text: string): StageResponse {
  try {
    const value: unknown = JSON.parse(text)

    return value && typeof value === 'object' ? (value as StageResponse) : {}
  } catch {
    return {}
  }
}

function uploadFailure(status: number, detail: unknown): string {
  if (typeof detail === 'string' && detail) {return detail}

  return status === 413
    ? 'File upload failed (413): the file is larger than the server or a proxy in front of it accepts'
    : `File upload failed (${status})`
}

type OnStaged = (path: string, name: string, staged?: HermesStagedUpload, mediaMime?: string) => void

/** A clip goes to /api/chat/media-upload (base64 JSON, as image-upload), not the 16 MiB file route. */
async function stageBrowserMedia(
  bootstrap: BrowserBootstrap,
  file: File,
  profile: null | string,
  onStaged: OnStaged
): Promise<string> {
  const { filename } = bufferedClip(file)

  const { response, text } = await browserFetch(bootstrap, {
    body: JSON.stringify({ data_url: await blobToDataUrl(file), filename }),
    headers: { 'Content-Type': 'application/json' },
    method: 'POST',
    path: '/api/chat/media-upload',
    profile,
    timeoutMs: 180_000
  })

  const payload = stageResponse(text)

  if (!response.ok || !payload.path) {
    throw new Error(uploadFailure(response.status, payload.detail))
  }

  onStaged(payload.path, filename, undefined, payload.mime_type)

  return payload.path
}

const CHUNKED_UPLOAD_THRESHOLD_BYTES = 8 * 1024 * 1024
const CHUNK_SIZE_BYTES = 8 * 1024 * 1024
const CHUNK_MAX_RETRIES = 3

async function stageChunkedBrowserFile(
  bootstrap: BrowserBootstrap,
  file: File,
  profile: null | string,
  onStaged: OnStaged
): Promise<string> {
  const filename = file.name || 'attachment'

  const initRes = await browserFetch(bootstrap, {
    body: JSON.stringify({ filename, profile, size: file.size }),
    headers: { 'Content-Type': 'application/json' },
    method: 'POST',
    path: '/api/chat/file-upload/init',
    profile,
    timeoutMs: 30_000
  })
  const initPayload = stageResponse(initRes.text) as StageResponse & { upload_id?: string }

  if (!initRes.response.ok || !initPayload.upload_id) {
    throw new Error(uploadFailure(initRes.response.status, initPayload.detail))
  }

  const uploadId = initPayload.upload_id

  for (let offset = 0; offset < file.size; offset += CHUNK_SIZE_BYTES) {
    const slice = file.slice(offset, Math.min(offset + CHUNK_SIZE_BYTES, file.size))
    let lastError: unknown = null

    for (let attempt = 0; attempt < CHUNK_MAX_RETRIES; attempt += 1) {
      try {
        const form = new FormData()
        form.append('upload_id', uploadId)
        form.append('offset', String(offset))
        if (profile) {form.append('profile', profile)}
        form.append('chunk', slice, filename)

        const chunkRes = await browserFetch(bootstrap, {
          body: form,
          method: 'POST',
          path: '/api/chat/file-upload/chunk',
          profile,
          timeoutMs: 120_000
        })

        if (chunkRes.response.ok) {
          lastError = null
          break
        }
        const chunkPayload = stageResponse(chunkRes.text)
        lastError = new Error(uploadFailure(chunkRes.response.status, chunkPayload.detail))
        if (chunkRes.response.status < 500 && chunkRes.response.status !== 408) {
          break
        }
      } catch (err) {
        lastError = err
      }
      await new Promise(resolve => setTimeout(resolve, 1000 * (attempt + 1)))
    }

    if (lastError) {
      throw lastError
    }
  }

  const doneRes = await browserFetch(bootstrap, {
    body: JSON.stringify({ filename, profile, upload_id: uploadId }),
    headers: { 'Content-Type': 'application/json' },
    method: 'POST',
    path: '/api/chat/file-upload/complete',
    profile,
    timeoutMs: 60_000
  })
  const donePayload = stageResponse(doneRes.text)

  if (!doneRes.response.ok || !donePayload.path) {
    throw new Error(uploadFailure(doneRes.response.status, donePayload.detail))
  }

  onStaged(donePayload.path, filename, donePayload.staged_upload)

  return donePayload.path
}

async function stageBrowserFile(
  bootstrap: BrowserBootstrap,
  file: File,
  profile: null | string,
  onStaged: OnStaged
): Promise<string> {
  // Small audio/video clips (<= 8 MiB, e.g. voice notes) use inline media-upload;
  // larger videos stream in 8 MiB chunks so mobile 4G+ never hits proxy 504 timeouts.
  if (droppedMediaKind(file, file.name) && file.size <= Math.min(BROWSER_MEDIA_INLINE_MAX_BYTES, CHUNKED_UPLOAD_THRESHOLD_BYTES)) {
    return stageBrowserMedia(bootstrap, file, profile, onStaged)
  }

  // The server refuses a larger file anyway, with a 413 that doesn't name the limit: say it here.
  // The reason leaves out the name, which a drop warning adds: a long name would push the reason
  // past readableError's length cap and lose the limit.
  if (file.size > BROWSER_UPLOAD_MAX_BYTES) {
    const capGiB = (BROWSER_UPLOAD_MAX_BYTES / (1024 * 1024 * 1024)).toFixed(0)
    throw new Error(
      `The file is larger than ${capGiB} GiB, the largest file the browser can attach.`
    )
  }

  if (file.size > CHUNKED_UPLOAD_THRESHOLD_BYTES) {
    return stageChunkedBrowserFile(bootstrap, file, profile, onStaged)
  }

  const form = new FormData()
  form.append('file', file, file.name || 'attachment')

  const { response, text } = await browserFetch(bootstrap, {
    body: form,
    method: 'POST',
    path: '/api/chat/file-upload',
    profile,
    timeoutMs: 120_000
  })

  const payload = stageResponse(text)

  if (!response.ok || !payload.path) {
    throw new Error(uploadFailure(response.status, payload.detail))
  }

  onStaged(payload.path, file.name, payload.staged_upload)

  return payload.path
}

function selectBrowserFiles(
  bootstrap: BrowserBootstrap,
  options: HermesSelectPathsOptions | undefined,
  fallbackProfile: null | string,
  onStaged: OnStaged
): Promise<string[]> {
  const { promise, reject, resolve } = Promise.withResolvers<string[]>()
  const input = document.createElement('input')
  input.type = 'file'
  input.multiple = Boolean(options?.multiple)
  input.style.display = 'none'

  const extensions = (options?.filters || []).flatMap(filter => filter.extensions || [])

  if (extensions.length) {
    input.accept = extensions.map(extension => `.${extension.replace(/^\./, '')}`).join(',')
  }

  const finish = () => input.remove()
  input.addEventListener(
    'cancel',
    () => {
      finish()
      resolve([])
    },
    { once: true }
  )
  input.addEventListener(
    'change',
    () => {
      // Snapshot the FileList before removing the input: detaching it clears
      // the live list, and staging is asynchronous.
      const files = Array.from(input.files || [])
      finish()

      const profile = options?.profile?.trim() || fallbackProfile || null

      // A multi-select is one user action, so one refused file (over the
      // upload cap, a proxy 413, a read error) must not discard its valid
      // siblings. Stage every file, keep the successes, and name each
      // failure in its own non-blocking notice. A batch where nothing
      // staged still rejects, so the caller's single error toast stays.
      void Promise.allSettled(files.map(file => stageBrowserFile(bootstrap, file, profile, onStaged))).then(results => {
        const paths: string[] = []
        const failures: { error: unknown; name: string }[] = []

        results.forEach((result, index) => {
          if (result.status === 'fulfilled') {
            paths.push(result.value)
          } else {
            failures.push({ error: result.reason, name: files[index]?.name || 'file' })
          }
        })

        if (failures.length > 0 && paths.length === 0) {
          reject(failures[0]!.error)

          return
        }

        for (const failure of failures) {
          const reason = readableError(failure.error, '').message || 'upload failed'

          notify({
            kind: 'error',
            title: translateNow('desktop.attachFailed'),
            message: `Could not attach ${failure.name}: ${reason}`
          })
        }

        resolve(paths)
      })
    },
    { once: true }
  )
  document.body.append(input)
  input.click()

  return promise
}

interface BrowserUploadsOptions {
  /** The serving gateway's base path. The preview wrapper runs on this origin, so its own scripts
   *  come from here even when the upload goes to a relayed gateway. */
  assetsBasePath: string
  /** Resolve both before a picker or encode can yield to a gateway switch. */
  currentTarget: () => { bootstrap: BrowserBootstrap; profile: string | null }
  /** Blob URLs handed to the page; the installer revokes them on unload. */
  objectUrls: Set<string>
  /** Only sandbox-wrapped HTML is eligible for the preview opener. */
  previewUrls: Set<string>
}

/** Browser bytes become server-side files the agent can read: images, drops, pastes, picks. */
export function createBrowserUploadsBridge({
  assetsBasePath,
  currentTarget,
  objectUrls,
  previewUrls
}: BrowserUploadsOptions): Pick<
  Window['hermesDesktop'],
  'getStagedFileDisplayName' | 'getStagedFileForAttach' | 'getStagedMediaMime' | 'saveImageBuffer' | 'savePastedText' | 'selectPaths' | 'stageFileForAttach'
> {
  const displayNames = new Map<string, string>()
  const stagedUploads = new Map<string, HermesStagedUpload>()
  const stagedMediaMimes = new Map<string, string>()

  const rememberStaged: OnStaged = (path, name, staged, mediaMime) => {
    // A clip staged by /api/chat/media-upload is already where the session reads it: the send
    // admits it by path and MIME instead of reading it back through the 16 MiB file read.
    if (mediaMime) {
      rememberBounded(stagedMediaMimes, path, mediaMime)
    }

    // Keep the existing string-path bridge for pickers and drops. Composer chips
    // carry this small source descriptor so draft cloning and retries retain it.
    if (staged?.path === path) {
      rememberBounded(stagedUploads, path, staged)
    }

    rememberBounded(displayNames, path, name)
  }

  const stageFileForAttach = async (file: File) => {
    const { bootstrap, profile } = currentTarget()

    return stageBrowserFile(bootstrap, file, profile, rememberStaged)
  }

  const saveBuffer = async (data: ArrayBuffer | Uint8Array, ext: string) => {
    const source = data instanceof Uint8Array ? data : new Uint8Array(data)
    const bytes = new Uint8Array(source.byteLength)
    bytes.set(source)

    const extension = normalizedExtension(ext)
    const imageMime = IMAGE_MIME_BY_EXTENSION[extension]

    if (UNSENDABLE_IMAGE_EXTENSIONS.has(extension)) {
      throw new Error("SVG and ICO images can't be attached in the browser. Attach a PNG, JPEG, GIF, WebP or BMP instead.")
    }

    // /api/chat/image-upload stores images up to 25 MiB, but the send reads the staged image back
    // with the 16 MiB file-read cap: refuse a larger one here, before it shows as attached.
    if (imageMime && bytes.byteLength > BROWSER_UPLOAD_MAX_BYTES) {
      throw new Error(
        `The image is larger than ${BROWSER_UPLOAD_MAX_BYTES / (1024 * 1024)} MiB, the largest image the browser can send.`
      )
    }

    if (imageMime) {
      const { bootstrap, profile } = currentTarget()
      const dataUrl = await blobToDataUrl(new Blob([bytes], { type: imageMime }))

      const uploaded = await browserApi<{ path?: string }>(bootstrap, {
        body: {
          data_url: dataUrl,
          filename: `desktop-upload${extension}`
        },
        method: 'POST',
        path: '/api/chat/image-upload',
        profile
      })

      return uploaded.path || ''
    }

    const isHtml = extension === '.htm' || extension === '.html'

    const blob = isHtml
      ? sandboxedHtmlBlob(bytes, assetsBasePath)
      : new Blob([bytes.buffer], { type: 'application/octet-stream' })

    const url = URL.createObjectURL(blob)
    objectUrls.add(url)

    if (isHtml) { previewUrls.add(url) }

    return url
  }

  return {
    getStagedFileDisplayName: (path: string) => displayNames.get(path),
    getStagedMediaMime: (path: string) => stagedMediaMimes.get(path),
    getStagedFileForAttach: (path: string) => stagedUploads.get(path),
    saveImageBuffer: saveBuffer,
    savePastedText: (text: string) => stageFileForAttach(new File([text], 'pasted.txt', { type: 'text/plain' })),
    selectPaths: async options => {
      if (options?.directories) {return []}

      const { bootstrap, profile } = currentTarget()

      return selectBrowserFiles(bootstrap, options, profile, rememberStaged)
    },
    stageFileForAttach
  }
}
