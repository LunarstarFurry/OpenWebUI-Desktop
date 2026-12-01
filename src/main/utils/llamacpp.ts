// @ts-nocheck

import * as fs from 'fs'
import * as path from 'path'
import { execFileSync } from 'child_process'

import * as tar from 'tar'
import * as pty from 'node-pty'
import log from 'electron-log'

import {
  getConfig,
  setConfig,
  getInstallDir,
  portInUse,
  downloadFileWithProgress
} from './index'

import { getModelsDir } from './huggingface'
import { ServiceLock, isProcessAlive } from './service-lock'

// ─── State ──────────────────────────────────────────────

let ptyProcess: pty.IPty | null = null
let pid: number | null = null
let url: string | null = null
let status: string | null = null // null | setting-up | starting | started | stopped | failed
let logBuffer: string[] = []

const lock = new ServiceLock('llamacpp')

let statusEmitter: ((type: string, data?: any) => void) | null = null
export const setLlamaCppStatusEmitter = (emitter: (type: string, data?: any) => void) => {
  statusEmitter = emitter
}
let binaryPath: string | null = null

// ─── Public Getters ─────────────────────────────────────

export const getLlamaCppInfo = () => {
  // Lazily discover a cached binary on cold boot so the UI never falsely
  // reports "not installed" when the files are actually on disk.
  if (!binaryPath) {
    const cacheBase = path.join(getInstallDir(), 'llama.cpp')
    try {
      if (fs.existsSync(cacheBase)) {
        const dirs = fs.readdirSync(cacheBase, { withFileTypes: true })
          .filter((d) => d.isDirectory())
        for (const d of dirs) {
          const found = findBinary(path.join(cacheBase, d.name))
          if (found) {
            binaryPath = found
            break
          }
        }
      }
    } catch {
      // Ignore — best-effort discovery
    }
  }

  // Extract version tag from binaryPath — the tag is the directory name
  // directly under the llama.cpp cache dir, e.g. …/llama.cpp/<tag>/bin/llama-server
  let version: string | null = null
  let installedVariant: string | null = null
  if (binaryPath) {
    const cacheBase = path.join(getInstallDir(), 'llama.cpp')
    const relative = path.relative(cacheBase, binaryPath)
    const tag = relative.split(path.sep)[0]
    if (tag) {
      version = tag
      const variantFile = path.join(cacheBase, tag, '.variant')
      if (fs.existsSync(variantFile)) {
        try { installedVariant = fs.readFileSync(variantFile, 'utf8').trim() } catch {}
      } else if (process.platform === 'win32') {
        const tagDir = path.join(cacheBase, tag)
        if (fs.existsSync(path.join(tagDir, 'cudart64_13.dll'))) installedVariant = 'cuda-13.4'
        else if (fs.existsSync(path.join(tagDir, 'cudart64_12.dll'))) installedVariant = 'cuda-12.4'
      }
    }
  }
  return { url, status, pid, binaryPath, version, installedVariant }
}

export const getLlamaCppPty = (): pty.IPty | null => ptyProcess
export const getLlamaCppLog = (): string[] => logBuffer

// ─── Asset Resolution ───────────────────────────────────

interface ReleaseAsset {
  name: string
  browser_download_url: string
}

/**
 * Detect installed NVIDIA driver max CUDA version via nvidia-smi.
 * Returns null if nvidia-smi is unavailable or no NVIDIA GPU is present.
 */
const detectNvidiaCudaVersion = (): { major: number; minor: number } | null => {
  try {
    const output = execFileSync('nvidia-smi', [], {
      timeout: 5000,
      stdio: 'pipe',
      encoding: 'utf8'
    })
    const match = output.match(/CUDA(?:\s+UMD)?\s+Version:\s*(\d+)\.(\d+)/i)
    return {
      major: match ? parseInt(match[1], 10) : 0,
      minor: match ? parseInt(match[2], 10) : 0
    }
  } catch {
    return null
  }
}

/**
 * Detect the best GPU variant for the current platform.
 * Returns 'cuda' for NVIDIA GPUs (resolved against live release assets & driver CUDA version),
 * or 'vulkan', 'rocm', 'cpu'.
 */
const detectBestVariant = (): string => {
  const platform = process.platform

  // macOS: Metal is baked into the macOS binary; no variant choice needed.
  if (platform === 'darwin') return 'cpu'

  // Check for NVIDIA GPU (CUDA) — exact CUDA build is picked dynamically from release assets
  if ((platform === 'win32' || platform === 'linux') && detectNvidiaCudaVersion() !== null) {
    return 'cuda'
  }

  // Check for Vulkan support
  try {
    execFileSync('vulkaninfo', ['--summary'], { timeout: 5000, stdio: 'pipe' })
    return 'vulkan'
  } catch {
    // Vulkan not available
  }

  // Linux: check for ROCm (AMD GPU)
  if (platform === 'linux') {
    try {
      if (fs.existsSync('/opt/rocm') || fs.existsSync('/usr/lib/rocm')) {
        return 'rocm'
      }
    } catch {
      // ROCm not available
    }
  }

  return 'cpu'
}

/**
 * Resolve the variant — if 'auto' or empty, detect the best one.
 */
const resolveVariant = (variant: string | undefined): string => {
  if (!variant || variant === 'auto') {
    const detected = detectBestVariant()
    log.info(`Auto-detected variant: ${detected}`)
    return detected
  }
  return variant
}

/**
 * Determine the correct release asset name for this platform/arch/variant.
 */
const getAssetPattern = (tag: string, variant: string): { pattern: string; isZip: boolean } => {
  const platform = process.platform
  const arch = process.arch

  if (platform === 'darwin') {
    const archStr = arch === 'arm64' ? 'arm64' : 'x64'
    return { pattern: `llama-${tag}-bin-macos-${archStr}.tar.gz`, isZip: false }
  }

  if (platform === 'linux') {
    const archStr = arch === 'arm64' ? 'arm64' : 'x64'
    if (variant.startsWith('cuda-')) {
      return { pattern: `llama-${tag}-bin-ubuntu-${variant}-${archStr}.tar.gz`, isZip: false }
    }
    if (variant === 'cuda') {
      return { pattern: `llama-${tag}-bin-ubuntu-cuda-12.8-${archStr}.tar.gz`, isZip: false }
    }
    const variantMap: Record<string, string> = {
      cpu: `llama-${tag}-bin-ubuntu-x64.tar.gz`,
      vulkan: `llama-${tag}-bin-ubuntu-vulkan-x64.tar.gz`,
      rocm: `llama-${tag}-bin-ubuntu-rocm-10.0-x64.tar.gz`
    }
    const name = variantMap[variant] ?? variantMap.cpu
    return { pattern: name, isZip: false }
  }

  if (platform === 'win32') {
    const archStr = arch === 'arm64' ? 'arm64' : 'x64'
    if (variant.startsWith('cuda-')) {
      return { pattern: `llama-${tag}-bin-win-${variant}-${archStr}.zip`, isZip: true }
    }
    if (variant === 'cuda') {
      return { pattern: `llama-${tag}-bin-win-cuda-12.4-${archStr}.zip`, isZip: true }
    }
    const variantMap: Record<string, string> = {
      cpu: `llama-${tag}-bin-win-cpu-${archStr}.zip`,
      vulkan: `llama-${tag}-bin-win-vulkan-x64.zip`
    }
    const name = variantMap[variant] ?? variantMap.cpu
    return { pattern: name, isZip: true }
  }

  return { pattern: `llama-${tag}-bin-ubuntu-x64.tar.gz`, isZip: false }
}

const getCudartPattern = (variant: string): string | null => {
  if (process.platform !== 'win32') return null
  if (variant.startsWith('cuda-')) {
    const archStr = process.arch === 'arm64' ? 'arm64' : 'x64'
    return `cudart-llama-bin-win-${variant}-${archStr}.zip`
  }
  return null
}

interface CudaAssetCandidate {
  asset: ReleaseAsset
  major: number
  minor: number
  v: string
}

/**
 * Parse and sort (newest first) all CUDA assets available in a llama.cpp release
 * for the current platform and CPU architecture.
 */
const getCudaAssetCandidates = (assets: ReleaseAsset[]): CudaAssetCandidate[] => {
  if (process.platform !== 'win32' && process.platform !== 'linux') return []
  const archStr = process.arch === 'arm64' ? 'arm64' : 'x64'
  const regex = process.platform === 'win32'
    ? new RegExp(`^llama-.*-bin-win-cuda-(\\d+)\\.(\\d+)-${archStr}\\.zip$`)
    : new RegExp(`^llama-.*-bin-ubuntu-cuda-(\\d+)\\.(\\d+)-${archStr}\\.tar\\.gz$`)

  return assets
    .map((a) => {
      const m = a.name.match(regex)
      if (!m) return null
      const major = parseInt(m[1], 10)
      const minor = parseInt(m[2], 10)
      return { asset: a, major, minor, v: `cuda-${major}.${minor}` }
    })
    .filter((c): c is CudaAssetCandidate => c !== null)
    .sort((a, b) => b.major - a.major || b.minor - a.minor)
}

const resolveReleaseAsset = (
  releaseData: any,
  tag: string,
  variant: string
): {
  pattern: string
  isZip: boolean
  downloadUrl: string
  cudartName: string | null
  cudartUrl: string | null
  resolvedVariant: string
} => {
  const assets = (releaseData?.assets as ReleaseAsset[]) ?? []
  const { pattern: exactPattern, isZip } = getAssetPattern(tag, variant)
  let pattern = exactPattern
  let resolvedVariant = variant
  let asset = variant === 'cuda' ? undefined : assets.find((a) => a.name === exactPattern)

  if ((variant === 'cuda' || (!asset && variant.startsWith('cuda-'))) && assets.length > 0) {
    const candidates = getCudaAssetCandidates(assets)
    if (candidates.length > 0) {
      const driverCuda = detectNvidiaCudaVersion()
      const fitsDriver = (c: CudaAssetCandidate): boolean =>
        !driverCuda ||
        driverCuda.major === 0 ||
        c.major < driverCuda.major ||
        (c.major === driverCuda.major && c.minor <= driverCuda.minor)

      let chosen: CudaAssetCandidate | undefined
      if (variant === 'cuda') {
        chosen = candidates.find(fitsDriver) ?? candidates[0]
      } else {
        const reqMatch = variant.match(/^cuda-(\d+)\.(\d+)$/)
        const reqMajor = reqMatch ? parseInt(reqMatch[1], 10) : null
        chosen =
          candidates.find((c) => reqMajor !== null && c.major === reqMajor && fitsDriver(c)) ??
          candidates.find((c) => reqMajor !== null && c.major === reqMajor) ??
          candidates.find(fitsDriver) ??
          candidates[0]
      }

      if (chosen) {
        asset = chosen.asset
        pattern = chosen.asset.name
        resolvedVariant = chosen.v
        log.info(`[llama.cpp] Resolved variant "${variant}" to release asset ${pattern}`)
      }
    }
  }

  const downloadUrl = asset?.browser_download_url || `https://github.com/ggml-org/llama.cpp/releases/download/${tag}/${pattern}`
  const cudartName = getCudartPattern(resolvedVariant)
  let cudartUrl: string | null = null
  if (cudartName) {
    const cudartAsset = assets.find((a) => a.name === cudartName)
    cudartUrl = cudartAsset?.browser_download_url || `https://github.com/ggml-org/llama.cpp/releases/download/${tag}/${cudartName}`
  }

  return { pattern, isZip, downloadUrl, cudartName, cudartUrl, resolvedVariant }
}

let variantsCache: { ts: number; data: { value: string; label: string }[] } | null = null
const VARIANTS_CACHE_TTL_MS = 10 * 60 * 1000

/**
 * Fetch available CUDA variants from the latest llama.cpp GitHub release for this platform/arch.
 */
export const getAvailableLlamaVariants = async (): Promise<{ value: string; label: string }[]> => {
  if (process.platform !== 'win32' && process.platform !== 'linux') return []
  if (variantsCache && Date.now() - variantsCache.ts < VARIANTS_CACHE_TTL_MS) {
    return variantsCache.data
  }
  try {
    const releaseData = await fetchLlamaReleaseData('latest')
    const candidates = getCudaAssetCandidates((releaseData?.assets as ReleaseAsset[]) ?? [])
    const seen = new Set<string>()
    const result: { value: string; label: string }[] = []
    for (const c of candidates) {
      if (seen.has(c.v)) continue
      seen.add(c.v)
      result.push({ value: c.v, label: `CUDA ${c.major}.${c.minor}` })
    }
    if (result.length > 0) {
      variantsCache = { ts: Date.now(), data: result }
    }
    return result
  } catch (err) {
    log.warn('[llama.cpp] Failed to fetch available variants:', err)
    return []
  }
}

const FALLBACK_LLAMA_TAG = 'b11750'

const fetchLlamaReleaseData = async (version: string): Promise<any> => {
  const headers = {
    Accept: 'application/vnd.github.v3+json',
    'User-Agent': 'OpenWebUI-Desktop'
  }

  try {
    if (version && version !== 'latest') {
      const response = await fetch(`https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/${version}`, {
        headers,
        signal: AbortSignal.timeout(10000)
      })
      if (response.ok) return await response.json()
    } else {
      const response = await fetch('https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10', {
        headers,
        signal: AbortSignal.timeout(10000)
      })
      if (response.ok) {
        const releases = await response.json()
        const buildRelease = releases.find((r: any) => r.tag_name?.startsWith('b') && Array.isArray(r.assets) && r.assets.length > 5)
        if (buildRelease) return buildRelease
      }
      const latestResp = await fetch('https://api.github.com/repos/ggml-org/llama.cpp/releases/latest', {
        headers,
        signal: AbortSignal.timeout(8000)
      })
      if (latestResp.ok) {
        const data = await latestResp.json()
        if (Array.isArray(data.assets) && data.assets.length > 5) return data
      }
    }
  } catch (err) {
    log.warn('[llama.cpp] GitHub API request failed:', err)
  }

  const tag = (version && version !== 'latest') ? version : FALLBACK_LLAMA_TAG
  log.info(`[llama.cpp] Using fallback tag: ${tag}`)
  return {
    tag_name: tag,
    assets: []
  }
}

/**
 * Find the llama-server binary inside the extracted directory.
 */
const findBinary = (dir: string): string | null => {
  const exeName = process.platform === 'win32' ? 'llama-server.exe' : 'llama-server'

  const candidates = [
    path.join(dir, exeName),
    path.join(dir, 'bin', exeName),
    path.join(dir, 'build', 'bin', exeName)
  ]

  for (const candidate of candidates) {
    if (fs.existsSync(candidate)) return candidate
  }

  try {
    const entries = fs.readdirSync(dir, { withFileTypes: true })
    for (const entry of entries) {
      if (entry.isDirectory()) {
        const nested = path.join(dir, entry.name, exeName)
        if (fs.existsSync(nested)) return nested
        const nestedBin = path.join(dir, entry.name, 'bin', exeName)
        if (fs.existsSync(nestedBin)) return nestedBin
      }
    }
  } catch {}

  return null
}

// ─── Setup (Download & Extract) ─────────────────────────


let isCheckingUpdate = false

export const downloadAndExtractLlamaVersion = async (
  tag: string,
  variant: string,
  onProgress?: (text: string, progress?: number, downloaded?: number, total?: number) => void
): Promise<string> => {
  const cacheBase = path.join(getInstallDir(), 'llama.cpp')
  const versionDir = path.join(cacheBase, tag)
  if (!fs.existsSync(versionDir)) {
    fs.mkdirSync(versionDir, { recursive: true })
  }

  const releaseData = await fetchLlamaReleaseData(tag)
  const { pattern, isZip, downloadUrl, cudartName, cudartUrl } = resolveReleaseAsset(releaseData, tag, variant)

  const downloadPath = path.join(versionDir, pattern)
  onProgress?.(`Downloading ${pattern}…`, 0)

  await downloadFileWithProgress(downloadUrl, downloadPath, (progress, downloaded, total) => {
    onProgress?.(`Downloading engine (${(downloaded / 1048576).toFixed(0)} / ${(total / 1048576).toFixed(0)} MB)…`, progress, downloaded, total)
  })

  onProgress?.('Extracting engine…', 100)
  if (isZip) {
    if (process.platform === 'win32') {
      execFileSync('tar', ['-xf', downloadPath, '-C', versionDir])
    } else {
      execFileSync('unzip', ['-o', downloadPath, '-d', versionDir])
    }
  } else {
    await tar.x({ cwd: versionDir, file: downloadPath })
  }
  try { fs.unlinkSync(downloadPath) } catch {}

  if (cudartName && cudartUrl) {
    const cudartPath = path.join(versionDir, cudartName)
    onProgress?.(`Downloading CUDA runtime…`, 0)

    await downloadFileWithProgress(cudartUrl, cudartPath, (p, downloaded, total) => {
      onProgress?.(`Downloading CUDA runtime (${(downloaded / 1048576).toFixed(0)} / ${(total / 1048576).toFixed(0)} MB)…`, p, downloaded, total)
    })

    onProgress?.('Extracting CUDA runtime…', 100)
    execFileSync('tar', ['-xf', cudartPath, '-C', versionDir])
    try { fs.unlinkSync(cudartPath) } catch {}
  }

  try {
    fs.writeFileSync(path.join(versionDir, '.variant'), variant, 'utf8')
  } catch {}

  const binary = findBinary(versionDir)
  if (!binary) {
    throw new Error(`llama-server binary not found in ${versionDir}`)
  }
  return binary
}

const triggerBackgroundUpdateCheck = (currentTag: string, variant: string) => {
  if (isCheckingUpdate) return
  isCheckingUpdate = true

  setTimeout(async () => {
    try {
      const releaseData = await fetchLlamaReleaseData('latest')
      const latestTag = releaseData.tag_name
      if (!latestTag || latestTag === currentTag) {
        isCheckingUpdate = false
        return
      }

      const cacheBase = path.join(getInstallDir(), 'llama.cpp')
      const targetDir = path.join(cacheBase, latestTag)
      const isMatchingVariant = (dir: string): boolean => {
        const variantFile = path.join(dir, '.variant')
        if (fs.existsSync(variantFile)) {
          try {
            const v = fs.readFileSync(variantFile, 'utf8').trim()
            if (v && v !== variant) return false
          } catch {}
        } else if (process.platform === 'win32') {
          if (variant.startsWith('cuda-13') && fs.existsSync(path.join(dir, 'cudart64_12.dll'))) return false
          if (variant.startsWith('cuda-12') && fs.existsSync(path.join(dir, 'cudart64_13.dll'))) return false
        }
        return true
      }

      if (fs.existsSync(targetDir) && findBinary(targetDir) && isMatchingVariant(targetDir)) {
        log.info(`Newer llama.cpp version ${latestTag} already downloaded on disk.`)
        statusEmitter?.('llamacpp:update-ready', { currentVersion: currentTag, newVersion: latestTag })
        isCheckingUpdate = false
        return
      }

      log.info(`Newer llama.cpp version available (${latestTag} > ${currentTag}). Downloading in background...`)
      statusEmitter?.('status:llamacpp-setup', {
        phase: 'downloading',
        text: `Downloading llama.cpp update (${latestTag})…`,
        progress: 0,
        newVersion: latestTag
      })

      await downloadAndExtractLlamaVersion(latestTag, variant, (text, progress, downloaded, total) => {
        statusEmitter?.('status:llamacpp-setup', {
          phase: 'downloading',
          text,
          progress: progress != null ? Math.round(progress) : null,
          downloaded,
          total,
          newVersion: latestTag
        })
      })

      log.info(`Background update to ${latestTag} complete!`)
      statusEmitter?.('status:llamacpp-setup', null)
      statusEmitter?.('llamacpp:update-ready', { currentVersion: currentTag, newVersion: latestTag })
    } catch (err) {
      log.warn('Background update check failed:', err)
      statusEmitter?.('status:llamacpp-setup', null)
    } finally {
      isCheckingUpdate = false
    }
  }, 4000)
}

export const setupLlamaCpp = async (
  onStatus?: (status: string) => void
): Promise<string> => {
  const config = await getConfig()
  const llamaConfig = config.llamaCpp ?? {}
  const version = llamaConfig.version || 'latest'
  const variant = resolveVariant(llamaConfig.variant)

  const cacheBase = path.join(getInstallDir(), 'llama.cpp')
  if (!fs.existsSync(cacheBase)) {
    fs.mkdirSync(cacheBase, { recursive: true })
  }

  const isMatchingVariant = (dir: string): boolean => {
    const variantFile = path.join(dir, '.variant')
    if (fs.existsSync(variantFile)) {
      try {
        const v = fs.readFileSync(variantFile, 'utf8').trim()
        if (v && v !== variant) return false
      } catch {}
    } else if (process.platform === 'win32') {
      if (variant.startsWith('cuda-13') && fs.existsSync(path.join(dir, 'cudart64_12.dll'))) return false
      if (variant.startsWith('cuda-12') && fs.existsSync(path.join(dir, 'cudart64_13.dll'))) return false
    }
    return true
  }

  // ── Check for existing cached binary before any network request ──
  // This allows llama.cpp to start offline when previously installed.
  if (version !== 'latest') {
    // Pinned version — check its specific directory
    const pinnedDir = path.join(cacheBase, version)
    const pinnedBinary = fs.existsSync(pinnedDir) && isMatchingVariant(pinnedDir) ? findBinary(pinnedDir) : null
    if (pinnedBinary) {
      log.info(`Using cached llama-server binary (pinned ${version}, ${variant}): ${pinnedBinary}`)
      binaryPath = pinnedBinary
      onStatus?.('Ready')
      return pinnedBinary
    }
  } else {
    // 'latest' — scan all cached version directories for a usable matching binary
    try {
      const cachedVersions = fs.readdirSync(cacheBase, { withFileTypes: true })
        .filter((d) => d.isDirectory())
        .map((d) => d.name)

      // Sort newest version first
      cachedVersions.sort((a, b) => b.localeCompare(a, undefined, { numeric: true, sensitivity: 'base' }))
      for (const cachedTag of cachedVersions) {
        const tagDir = path.join(cacheBase, cachedTag)
        if (isMatchingVariant(tagDir)) {
          const cachedBinary = findBinary(tagDir)
          if (cachedBinary) {
            log.info(`Found cached llama-server binary (${cachedTag}, ${variant}): ${cachedBinary}`)
            binaryPath = cachedBinary
            onStatus?.('Ready')
            triggerBackgroundUpdateCheck(cachedTag, variant)
            return cachedBinary
          }
        }
      }
    } catch {
      // Cache directory scan failed — proceed to network fetch
    }
  }

  onStatus?.('Fetching release info…')
  let releaseData: any
  try {
    releaseData = await fetchLlamaReleaseData(version)
  } catch (error) {
    if (binaryPath) {
      log.info('Network unavailable, using cached llama-server binary:', binaryPath)
      onStatus?.('Ready (offline)')
      return binaryPath
    }
    releaseData = { tag_name: FALLBACK_LLAMA_TAG, assets: [] }
  }

  const tag = releaseData.tag_name || FALLBACK_LLAMA_TAG
  log.info(`llama.cpp release tag: ${tag}`)

  const versionDir = path.join(cacheBase, tag)
  if (!fs.existsSync(versionDir)) {
    fs.mkdirSync(versionDir, { recursive: true })
  }

  const existingBinary = findBinary(versionDir)
  if (existingBinary && isMatchingVariant(versionDir)) {
    log.info(`llama-server binary already exists (${variant}): ${existingBinary}`)
    binaryPath = existingBinary
    return existingBinary
  }

  if (existingBinary && !isMatchingVariant(versionDir)) {
    log.info(`Variant mismatch detected in ${versionDir} (expected ${variant}). Cleaning for re-download...`)
    onStatus?.(`Switching variant to ${variant}…`)
    await stopLlamaCpp()
    try {
      fs.rmSync(versionDir, { recursive: true, force: true })
      fs.mkdirSync(versionDir, { recursive: true })
    } catch (e) {
      log.error('Failed to clean old variant directory:', e)
    }
  }

  const { pattern, isZip, downloadUrl, cudartName, cudartUrl } = resolveReleaseAsset(releaseData, tag, variant)

  log.info(`Downloading asset: ${pattern} from ${downloadUrl}`)
  onStatus?.(`Downloading ${pattern}…`)

  const downloadPath = path.join(versionDir, pattern)
  if (!fs.existsSync(downloadPath)) {
    await downloadFileWithProgress(downloadUrl, downloadPath, (progress) => {
      onStatus?.(`Downloading… ${progress.toFixed(0)}%`)
    })
  }

  onStatus?.('Extracting…')
  log.info(`Extracting ${downloadPath} to ${versionDir}`)

  if (isZip) {
    try {
      if (process.platform === 'win32') {
        execFileSync('powershell', [
          '-Command',
          `Expand-Archive -Path "${downloadPath}" -DestinationPath "${versionDir}" -Force`
        ])
      } else {
        execFileSync('unzip', ['-o', downloadPath, '-d', versionDir])
      }
    } catch (error) {
      throw new Error(`Failed to extract zip: ${error?.message ?? error}`)
    }
  } else {
    await tar.x({ cwd: versionDir, file: downloadPath })
  }

  try {
    fs.unlinkSync(downloadPath)
  } catch {}

  // If Windows CUDA variant, also download & extract matching cudart runtime DLLs
  if (cudartName && cudartUrl) {
    const cudartPath = path.join(versionDir, cudartName)
    try {
      log.info(`Downloading CUDA runtime: ${cudartName}`)
      onStatus?.(`Downloading CUDA runtime…`)
      await downloadFileWithProgress(cudartUrl, cudartPath, (p) => {
        onStatus?.(`Downloading CUDA runtime… ${p.toFixed(0)}%`)
      })
      onStatus?.('Extracting CUDA runtime…')
      execFileSync('powershell', [
        '-Command',
        `Expand-Archive -Path "${cudartPath}" -DestinationPath "${versionDir}" -Force`
      ])
      try { fs.unlinkSync(cudartPath) } catch {}
    } catch (cErr) {
      log.warn(`Optional CUDA runtime download/extraction failed:`, cErr)
    }
  }

  if (process.platform !== 'win32') {
    const binary = findBinary(versionDir)
    if (binary) {
      try {
        fs.chmodSync(binary, 0o755)
      } catch {}
    }
  }

  try {
    fs.writeFileSync(path.join(versionDir, '.variant'), variant, 'utf8')
  } catch {}

  const resultBinary = findBinary(versionDir)
  if (!resultBinary) {
    throw new Error(`llama-server binary not found after extraction in ${versionDir}`)
  }

  log.info(`llama-server binary ready: ${resultBinary}`)
  binaryPath = resultBinary
  onStatus?.('Ready')
  return resultBinary
}

export const checkLlamaCppUpdate = async (): Promise<{ currentVersion: string | null; latestVersion: string | null; updateAvailable: boolean }> => {
  const currentInfo = getLlamaCppInfo()

  try {
    const releaseData = await fetchLlamaReleaseData('latest')
    const latestVersion = releaseData.tag_name
    const currentVersion = currentInfo.version
    
    if (!currentVersion) {
      return { currentVersion: null, latestVersion, updateAvailable: true }
    }
    
    return { 
      currentVersion, 
      latestVersion, 
      updateAvailable: currentVersion !== latestVersion 
    }
  } catch (error) {
    log.error('Failed to check for llama.cpp updates:', error)
    return { 
      currentVersion: currentInfo.version, 
      latestVersion: null, 
      updateAvailable: false 
    }
  }
}

export const updateLlamaCpp = async (
  onStatus?: (status: string) => void
): Promise<{ url?: string; status?: string; pid?: number; binaryPath?: string; version?: string | null }> => {
  onStatus?.('Checking for updates…')
  let releaseTag: string
  try {
    const releaseData = await fetchLlamaReleaseData('latest')
    releaseTag = releaseData.tag_name
  } catch (error) {
    throw new Error(
      `Cannot update llama.cpp: unable to reach GitHub. ` +
      `Please check your internet connection. (${error?.message ?? error})`
    )
  }

  await stopLlamaCpp()
  
  const currentInfo = getLlamaCppInfo()
  if (currentInfo.version) {
    const cacheDir = path.join(getInstallDir(), 'llama.cpp', currentInfo.version)
    if (fs.existsSync(cacheDir)) {
      onStatus?.('Removing old version…')
      try {
        fs.rmSync(cacheDir, { recursive: true, force: true })
      } catch (err) {
        log.error(`Failed to remove old llama.cpp cache at ${cacheDir}:`, err)
      }
    }
  }
  
  const config = await getConfig()
  await setConfig({ llamaCpp: { ...config.llamaCpp, version: 'latest' } })
  onStatus?.('Downloading update…')
  await setupLlamaCpp(onStatus)
  
  return getLlamaCppInfo()
}

// ─── Lifecycle ──────────────────────────────────────────

export const startLlamaCpp = async (
  onStatus?: (status: string) => void
): Promise<{ url: string; pid: number }> => {
  if (!lock.acquire()) {
    return { url, pid }
  }

  await stopLlamaCpp()

  status = 'setting-up'
  onStatus?.('Setting up llama.cpp…')

  const binary = await setupLlamaCpp(onStatus)

  status = 'starting'
  onStatus?.('Starting llama-server…')

  const config = await getConfig()
  const llamaConfig = config.llamaCpp ?? {}
  const host = '127.0.0.1'

  let desiredPort = llamaConfig.port || 18881
  let availablePort = desiredPort
  while (await portInUse(availablePort, host)) {
    availablePort++
    if (availablePort > desiredPort + 100) {
      throw new Error('No available port found for llama-server')
    }
  }

  const extraArgs = llamaConfig.extraArgs ?? []
  const modelsDir = getModelsDir()
  const commandArgs = ['--host', host, '--port', availablePort.toString(), '--models-dir', modelsDir, ...extraArgs]

  log.info('Starting llama-server:', binary, commandArgs.join(' '))

  let spawned: pty.IPty
  try {
    spawned = pty.spawn(binary, commandArgs, {
      name: 'xterm-256color',
      cols: 200,
      rows: 50,
      env: {
        ...process.env,
        ...(config.envVars ?? {})
      }
    })
  } catch (error) {
    status = 'failed'
    throw new Error(`Failed to spawn llama-server: ${error?.message ?? error}`)
  }

  const spawnedPid = spawned.pid
  logBuffer = []
  ptyProcess = spawned
  pid = spawnedPid

  spawned.onData((data: string) => {
    logBuffer.push(data)
    log.info(`[llamacpp:${spawnedPid}] ${data.replace(/[\r\n]+/g, ' ').trim()}`)
  })

  spawned.onExit(({ exitCode, signal }) => {
    log.info(`[llamacpp:${spawnedPid}] Exited code=${exitCode} signal=${signal}`)
    const exitMsg = `\r\n[Process exited with code ${exitCode}${signal ? ` signal ${signal}` : ''}]\r\n`
    logBuffer.push(exitMsg)
    ptyProcess = null
    pid = null
    url = null
    status = 'stopped'
  })

  const serverUrl = `http://${host}:${availablePort}`
  const maxAttempts = 30
  let ready = false

  for (let i = 0; i < maxAttempts; i++) {
    await new Promise((r) => setTimeout(r, 1000))
    try {
      const resp = await fetch(`${serverUrl}/health`, { signal: AbortSignal.timeout(2000) })
      if (resp.ok) {
        const body = await resp.json()
        if (body.status === 'ok' || body.status === 'no slot available') {
          ready = true
          break
        }
      }
    } catch {
      // Not ready yet
    }
  }

  if (!ready) {
    log.warn('llama-server did not report healthy within 30s, continuing anyway')
  }

  url = serverUrl
  status = 'started'
  log.info(`llama-server started — PID: ${spawnedPid}, URL: ${serverUrl}`)

  return { url: serverUrl, pid: spawnedPid }
}

export const stopLlamaCpp = async (): Promise<void> => {
  if (ptyProcess) {
    try {
      ptyProcess.kill()
    } catch (e) {
      log.warn('Failed to kill llama-server PTY:', e)
    }
    await new Promise((r) => setTimeout(r, 2000))
    if (pid) {
      try {
        process.kill(pid, 0)
        process.kill(pid, 'SIGKILL')
      } catch {
        // already dead
      }
    }
  }
  ptyProcess = null
  pid = null
  url = null
  status = null
  logBuffer = []
  lock.release()
}

/**
 * Validate whether the tracked llama.cpp process is still alive.
 * Used for crash recovery on app startup.
 */
export const validateLlamaCppProcess = (): boolean => {
  if (!pid) return false
  if (isProcessAlive(pid)) return true
  // Stale PID — clean up
  pid = null
  status = null
  lock.release()
  return false
}

/**
 * Uninstall llama.cpp — stop the server and remove all downloaded binaries.
 */
export const uninstallLlamaCpp = async (): Promise<void> => {
  await stopLlamaCpp()

  const cacheBase = path.join(getInstallDir(), 'llama.cpp')
  if (fs.existsSync(cacheBase)) {
    fs.rmSync(cacheBase, { recursive: true, force: true })
    log.info('Removed llama.cpp directory:', cacheBase)
  }

  binaryPath = null
}
