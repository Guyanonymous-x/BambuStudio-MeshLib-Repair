# Compiles the changed Bambu Studio from source (Windows x64).
#
#   powershell -ExecutionPolicy Bypass -File build.ps1 -Step deps    (once, long)
#   powershell -ExecutionPolicy Bypass -File build.ps1 -Step app
#
# Needs: Microsoft C++ Build Tools 2026 with CMake and a Windows SDK, git, and a portable
# Strawberry Perl unpacked in tools\perl. Same options as Bambu's own GitHub build.
param(
    [Parameter(Mandatory)][ValidateSet('deps', 'app')][string]$Step,
    [int]$Threads = 10
)
$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$source = "$root\source"
$prefix = "$root\deps\out"

# stay out of the way of whoever is using the computer (child processes inherit this)
$self = Get-Process -Id $PID
$self.PriorityClass = 'BelowNormal'
$self.ProcessorAffinity = [IntPtr]([long][math]::Pow(2, [math]::Min($Threads, [Environment]::ProcessorCount)) - 1)

$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$vs = & $vswhere -products * -version '[18,19)' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath | Select-Object -First 1
if (-not $vs) { throw 'Microsoft C++ Build Tools 2026 were not found.' }
$cmake = "$vs\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin"
$sdk = Get-ChildItem "${env:ProgramFiles(x86)}\Windows Kits\10\Include" -Directory | Where-Object Name -Match '^10\.' |
    Sort-Object { [version]$_.Name } | Select-Object -Last 1

# only perl itself: Strawberry's own compiler and libraries must not be picked up by CMake
$env:PATH = "$cmake;$root\tools\perl\perl\bin;$env:PATH"
$env:TEMP = $env:TMP = "$root\build\temp"
New-Item -ItemType Directory -Force $env:TEMP | Out-Null
$env:CMAKE_BUILD_PARALLEL_LEVEL = "$Threads"
$env:MSBUILDDISABLENODEREUSE = '1'
$env:PKG_CONFIG_EXECUTABLE = "$($root.Replace([char]92, [char]47))/tools/perl/perl/bin/pkg-config.bat"
$env:GIT_CONFIG_COUNT = '1'; $env:GIT_CONFIG_KEY_0 = 'core.longpaths'; $env:GIT_CONFIG_VALUE_0 = 'true'

function Invoke-Tool([string[]]$Arguments) {
    & cmake.exe @Arguments
    if ($LASTEXITCODE -ne 0) { throw "cmake $($Arguments -join ' ') ended with code $LASTEXITCODE" }
}

Set-Location $source  # git must see the source folder, see the note at the library build
$common = @('-G', 'Visual Studio 18 2026', '-A', 'x64', '-DCMAKE_BUILD_TYPE=Release')
$began = Get-Date
if ($Step -eq 'deps') {
    # Must be built inside the source folder, like Bambu's own build: anywhere else in a git folder,
    # "git apply" silently skips the fixes Bambu makes to these libraries.
    Invoke-Tool (@('-S', "$source\deps", '-B', "$source\deps\build", "-DDESTDIR=$($prefix.Replace('\','/'))", '-DDEP_DEBUG=OFF') + $common)
    # one library after the other, each using all allowed threads
    Invoke-Tool @('--build', "$source\deps\build", '--config', 'Release', '--target', 'deps', '--', '-m:1', '-v:minimal')
}
else {
    # Bambu's ready-made FFmpeg names its folder "./dist"; give it the real one
    $libs = $prefix.Replace([char]92, [char]47) + '/usr/local'
    foreach ($file in Get-ChildItem "$prefix\usr\local\lib\pkgconfig\*.pc") {
        $lines = [IO.File]::ReadAllText($file.FullName)
        if ($lines -match '(?m)=\./dist') { [IO.File]::WriteAllText($file.FullName, ($lines -replace '(?m)=\./dist', "=$libs")) }
    }
    Invoke-Tool (@('-S', $source, '-B', "$root\build\app", '-DBBL_RELEASE_TO_PUBLIC=1', '-DBBL_INTERNAL_TESTING=0',
            "-DCMAKE_PREFIX_PATH=$($prefix.Replace('\','/'))/usr/local", "-DCMAKE_INSTALL_PREFIX=$($root.Replace('\','/'))/build/install",
            "-DWIN10SDK_PATH=$($sdk.FullName.Replace('\','/'))") + $common)
    Invoke-Tool @('--build', "$root\build\app", '--config', 'Release', '--target', 'install', '--', '-m:1', "-p:CL_MPCount=$Threads", '-v:minimal')
}
'Finished in {0:hh\:mm\:ss}' -f ((Get-Date) - $began)
