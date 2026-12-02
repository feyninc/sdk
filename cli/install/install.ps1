# Installs the feyn CLI: irm https://feyn.ai/install.ps1 | iex
#   $env:FEYN_VERSION = "v0.1.0"     a specific release (default: latest)
#   $env:FEYN_INSTALL_DIR = "DIR"    where to put feyn.exe (default: ~\.feyn\bin)
#   $env:FEYN_NO_MODIFY_PATH = "1"   don't add the directory to your user PATH
$ErrorActionPreference = "Stop"

$BaseUrl = if ($env:FEYN_DOWNLOAD_URL) { $env:FEYN_DOWNLOAD_URL } else { "https://feyn.ai/cli" }
$Version = if ($env:FEYN_VERSION) { $env:FEYN_VERSION } else { "latest" }
$InstallDir = if ($env:FEYN_INSTALL_DIR) { $env:FEYN_INSTALL_DIR } else { Join-Path $HOME ".feyn\bin" }

if (-not [Environment]::Is64BitOperatingSystem) { throw "feyn needs 64-bit Windows" }
$Archive = "feyn-cli-x86_64-pc-windows-msvc.zip"
$Url = "$BaseUrl/$Version/$Archive"
$Temp = Join-Path ([IO.Path]::GetTempPath()) ([Guid]::NewGuid())
New-Item -ItemType Directory -Path $Temp | Out-Null
try {
  Write-Host "Downloading $Url"
  Invoke-WebRequest -UseBasicParsing -Uri $Url -OutFile (Join-Path $Temp $Archive)
  $Expected = ((Invoke-WebRequest -UseBasicParsing -Uri "$Url.sha256").Content -split "\s+")[0]
  $Actual = (Get-FileHash (Join-Path $Temp $Archive) -Algorithm SHA256).Hash
  if ($Expected -ne $Actual) { throw "checksum mismatch for $Archive" }

  Expand-Archive -Path (Join-Path $Temp $Archive) -DestinationPath $Temp
  $Binary = Get-ChildItem -Path $Temp -Recurse -Filter feyn.exe | Select-Object -First 1
  if (-not $Binary) { throw "no feyn.exe in $Archive" }
  New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
  Copy-Item $Binary.FullName (Join-Path $InstallDir "feyn.exe") -Force
  Write-Host "Installed $(& (Join-Path $InstallDir 'feyn.exe') --version) to $InstallDir\feyn.exe"
} finally {
  Remove-Item -Recurse -Force $Temp
}

$UserPath = [Environment]::GetEnvironmentVariable("Path", "User")
if (($UserPath -split ";") -notcontains $InstallDir) {
  if ($env:FEYN_NO_MODIFY_PATH -eq "1") {
    Write-Host "Add $InstallDir to your PATH."
  } else {
    [Environment]::SetEnvironmentVariable("Path", "$InstallDir;$UserPath", "User")
    $env:Path = "$InstallDir;$env:Path"
    Write-Host "Added $InstallDir to your user PATH. Open a new terminal to use feyn."
  }
}
