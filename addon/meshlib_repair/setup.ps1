# Installs or removes the MeshLib repair add-on. Started by the two .bat files next to Bambu Studio.
#
# Install:   checks the Bambu Studio version, shows the MeshLib licence, downloads Python, MeshLib and
#            the other libraries from their official sites (fixed versions and checksums), keeps the
#            original BambuStudio.dll and puts the changed one in its place.
# Uninstall: puts the original BambuStudio.dll back and removes everything that was downloaded.
#
# Everything stays inside this folder. Nothing is written to the registry or the user profile.
param(
    [ValidateSet('install', 'uninstall')][string]$Action = 'install',
    [string]$PackageFolder,          # use already downloaded packages from here (still checked)
    [switch]$AcceptMeshLibLicense,   # for scripted installs by someone who has read it
    [switch]$NoPause
)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
Add-Type -AssemblyName System.IO.Compression.FileSystem
[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12

$here = $PSScriptRoot
$bambu = Split-Path $here -Parent
$live = Join-Path $bambu 'BambuStudio.dll'
$original = Join-Path $here 'original\BambuStudio.dll'
$changed = Join-Path $here 'patched\BambuStudio.dll'
$runtime = Join-Path $here 'runtime'
$info = Get-Content (Join-Path $here 'addon.json') -Raw -Encoding UTF8 | ConvertFrom-Json

function Get-Sum([string]$Path) { (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLower() }

function Test-Writable {
    $probe = Join-Path $bambu ([IO.Path]::GetRandomFileName())
    try { [IO.File]::WriteAllText($probe, ''); [IO.File]::Delete($probe); $true } catch { $false }
}

function Assert-NotRunning {
    $exe = Join-Path $bambu 'bambu-studio.exe'
    $open = Get-Process -Name 'bambu-studio' -ErrorAction SilentlyContinue | Where-Object { -not $_.Path -or $_.Path -eq $exe }
    if ($open) { throw 'Bambu Studio is open. Save your work, close it, and start this again.' }
}

# Copy next to the target first, check it, then swap: a full disk or power cut never leaves half a file.
function Set-LiveDll([string]$From, [string]$Sum) {
    $fresh = "$live.new"
    Copy-Item -LiteralPath $From -Destination $fresh -Force
    if ((Get-Sum $fresh) -ne $Sum) { Remove-Item -LiteralPath $fresh; throw 'The copied file is damaged. Nothing was changed.' }
    try { [IO.File]::Replace($fresh, $live, [NullString]::Value) }
    catch { Remove-Item -LiteralPath $fresh -ErrorAction SilentlyContinue; throw "BambuStudio.dll could not be replaced. Is Bambu Studio still open? ($($_.Exception.Message))" }
}

function Get-Package($Package, [string]$Folder) {
    $name = $Package.url.Split('/')[-1]
    $target = Join-Path $Folder $name
    if ($PackageFolder) { Copy-Item -LiteralPath (Join-Path $PackageFolder $name) -Destination $target }
    else {
        Write-Host ("  {0} {1}  ({2:N0} MB)" -f $Package.name, $Package.version, ($Package.size / 1MB))
        for ($try = 1; ; $try++) {
            try { (New-Object Net.WebClient).DownloadFile($Package.url, $target); break }
            catch { if ($try -ge 3) { throw "Could not download $name. Check the internet connection. ($($_.Exception.Message))" }; Start-Sleep 3 }
        }
    }
    if ((Get-Sum $target) -ne $Package.sha256) { throw "$name does not match its published checksum and was not used." }
    $target
}

function Confirm-Licence([string]$MeshLibPackage) {
    $zip = [IO.Compression.ZipFile]::OpenRead($MeshLibPackage)
    try {
        $entry = $zip.Entries | Where-Object { $_.FullName -like '*.dist-info/licenses/LICENSE' } | Select-Object -First 1
        if (-not $entry) { throw 'The MeshLib licence text was not found in its package.' }
        $reader = New-Object IO.StreamReader($entry.Open(), [Text.Encoding]::UTF8)
        $text = $reader.ReadToEnd()
        $reader.Close()
    }
    finally { $zip.Dispose() }
    $file = Join-Path $here 'MeshLib licence.txt'
    [IO.File]::WriteAllText($file, ($text -replace "`r?`n", "`r`n"))
    if ($AcceptMeshLibLicense) { return }
    Write-Host "`n$text`n" -ForegroundColor Gray
    Write-Host 'MeshLib is made by AMV Consulting. It is not part of this add-on and has its own licence, shown above' -ForegroundColor Yellow
    Write-Host "(also saved as '$file')." -ForegroundColor Yellow
    Write-Host 'It is free for NON-COMMERCIAL and educational use only. Commercial use needs a licence from MeshLib.' -ForegroundColor Yellow
    if ((Read-Host 'Type YES if you have read and accept the MeshLib licence') -cne 'YES') { throw 'Licence not accepted. Nothing was installed.' }
}

# The changed BambuStudio.dll was built with a newer compiler than the original and crashes on an older runtime.
function Assert-CppRuntime {
    $need = [version]$info.cpp_runtime
    $file = Get-Item -LiteralPath (Join-Path ([Environment]::SystemDirectory) 'msvcp140.dll') -ErrorAction SilentlyContinue
    $have = if ($file) { New-Object version $file.VersionInfo.FileMajorPart, $file.VersionInfo.FileMinorPart } else { [version]'0.0' }
    if ($have -lt $need) {
        throw "This add-on needs the Microsoft Visual C++ Redistributable $need or newer (x64). Get it from Microsoft, then start this again:`n  https://aka.ms/vc14/vc_redist.x64.exe`nNothing was changed."
    }
}

function Install-AddOn {
    foreach ($needed in $live, (Join-Path $bambu 'bambu-studio.exe')) {
        if (-not (Test-Path -LiteralPath $needed)) { throw "Bambu Studio was not found in '$bambu'. Unzip this add-on into the folder that holds bambu-studio.exe." }
    }
    $sum = Get-Sum $live
    if ($sum -ne $info.original_sha256 -and $sum -ne $info.patched_sha256) {
        $version = (Get-Item -LiteralPath $live).VersionInfo.ProductVersion
        throw "This add-on is made for Bambu Studio $($info.bambu_version) only. The version here is different$(if ($version) { " ($version)" }). Nothing was changed."
    }
    if ((Get-Sum $changed) -ne $info.patched_sha256) { throw 'The add-on is damaged. Download and unzip it again.' }
    Assert-CppRuntime
    if ($sum -eq $info.patched_sha256 -and -not (Test-Path -LiteralPath $original)) { throw 'The original BambuStudio.dll is missing. Reinstall Bambu Studio, then start this again.' }

    $download = Join-Path $here 'download'
    $building = Join-Path $here 'runtime.new'
    foreach ($old in $download, $building) { if (Test-Path -LiteralPath $old) { Remove-Item -LiteralPath $old -Recurse -Force } }
    New-Item -ItemType Directory -Force $download, $building | Out-Null
    try {
        Write-Host 'Reading the MeshLib licence from its official package...'
        $files = @{}
        $files['meshlib'] = Get-Package ($info.packages | Where-Object name -EQ 'meshlib') $download
        Confirm-Licence $files['meshlib']
        Write-Host 'Downloading from python.org and pypi.org:'
        foreach ($package in $info.packages) { if (-not $files[$package.name]) { $files[$package.name] = Get-Package $package $download } }

        Write-Host 'Unpacking...'
        [IO.Compression.ZipFile]::ExtractToDirectory($files['python'], $building)
        $site = Join-Path $building 'site-packages'
        New-Item -ItemType Directory $site | Out-Null
        foreach ($package in $info.packages | Where-Object name -NE 'python') {
            $zip = [IO.Compression.ZipFile]::OpenRead($files[$package.name])
            try {
                $rootPath = [IO.Path]::GetFullPath($site) + '\'
                foreach ($entry in $zip.Entries) {
                    $target = [IO.Path]::GetFullPath((Join-Path $site $entry.FullName))
                    if (-not $target.StartsWith($rootPath, [StringComparison]::OrdinalIgnoreCase)) { throw 'Unexpected path in a package.' }
                    if ($entry.FullName.EndsWith('/')) { continue }
                    [IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($target)) | Out-Null
                    [IO.Compression.ZipFileExtensions]::ExtractToFile($entry, $target, $true)   # packages share some folders
                }
            }
            finally { $zip.Dispose() }
        }
        $pth = Get-ChildItem -LiteralPath $building -Filter 'python*._pth' | Select-Object -First 1
        [IO.File]::WriteAllLines($pth.FullName, @("$($pth.BaseName).zip", '.', 'site-packages'))

        Write-Host 'Testing the repair tool...'
        $test = & (Join-Path $building 'python.exe') -I (Join-Path $here 'app\selftest.py')
        if ($LASTEXITCODE -ne 0) { throw "The repair tool does not work on this computer:`n$($test -join "`n")" }

        Assert-NotRunning
        if (Test-Path -LiteralPath $runtime) { Remove-Item -LiteralPath $runtime -Recurse -Force }
        [IO.Directory]::Move($building, $runtime)
        if ($sum -eq $info.original_sha256) {
            New-Item -ItemType Directory -Force (Split-Path $original) | Out-Null
            Copy-Item -LiteralPath $live -Destination $original -Force
            if ((Get-Sum $original) -ne $info.original_sha256) { throw 'The backup of BambuStudio.dll failed. Nothing was changed.' }
            Set-LiveDll $changed $info.patched_sha256
        }
        [IO.File]::WriteAllText((Join-Path $runtime 'ready'), $info.addon_version)   # Bambu Studio looks for this
    }
    finally { foreach ($old in $download, $building) { if (Test-Path -LiteralPath $old) { Remove-Item -LiteralPath $old -Recurse -Force } } }
    Write-Host "`nDone. In Bambu Studio, right-click a model:" -ForegroundColor Green
    Write-Host '  Auto check and repair     repairs and checks it without questions'
    Write-Host '  Scan object for errors...    opens the window with every control'
}

function Uninstall-AddOn {
    $sum = Get-Sum $live
    if ($sum -eq $info.patched_sha256) {
        if (-not (Test-Path -LiteralPath $original) -or (Get-Sum $original) -ne $info.original_sha256) {
            throw 'The saved original BambuStudio.dll is missing or damaged. Reinstall Bambu Studio to get it back.'
        }
        Set-LiveDll $original $info.original_sha256
        Write-Host 'The original BambuStudio.dll is back in place.'
    }
    else { Write-Host 'BambuStudio.dll is not the one from this add-on (Bambu Studio was updated or never changed), so it is left alone.' }
    foreach ($made in 'runtime', 'original', 'work', 'settings') {
        $path = Join-Path $here $made
        if (Test-Path -LiteralPath $path) { Remove-Item -LiteralPath $path -Recurse -Force }
    }
    foreach ($made in 'settings.json', 'MeshLib licence.txt') {
        $path = Join-Path $here $made
        if (Test-Path -LiteralPath $path) { Remove-Item -LiteralPath $path -Force }
    }
    Write-Host "`nRemoved. You can now delete the folder 'meshlib_repair' and the two MeshLib .bat files." -ForegroundColor Green
}

$code = 0
try {
    Write-Host "MeshLib repair $($info.addon_version) for Bambu Studio $($info.bambu_version)`n" -ForegroundColor Cyan
    if (-not (Test-Path -LiteralPath $live)) { throw "Bambu Studio was not found in '$bambu'. Unzip this add-on into the folder that holds bambu-studio.exe." }
    Assert-NotRunning
    if (-not (Test-Writable)) {
        if (([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
            throw "Windows does not allow writing in '$bambu'."
        }
        Write-Host 'This folder is protected by Windows, so it will ask for administrator permission.'
        $again = @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', "`"$PSCommandPath`"", '-Action', $Action)
        $code = (Start-Process powershell.exe -Verb RunAs -ArgumentList $again -Wait -PassThru).ExitCode
        $NoPause = $true
    }
    elseif ($Action -eq 'install') { Install-AddOn }
    else { Uninstall-AddOn }
}
catch {
    Write-Host "`n$($_.Exception.Message)" -ForegroundColor Red
    $code = 1
}
if (-not $NoPause) { Read-Host "`nPress Enter to close" | Out-Null }
exit $code
