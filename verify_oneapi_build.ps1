param(
    [Parameter(Mandatory = $true)][string]$BuildDir,
    [Parameter(Mandatory = $true)][string]$OneApiStack,
    [string]$OneApiStacksFile = 'perf\oneapi-stacks.json',
    [string]$OutputPath = ''
)

$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'perf\PerfCommon.ps1')

function Get-RequiredOneApiMetadataValue {
    param(
        [Parameter(Mandatory = $true)]$Metadata,
        [Parameter(Mandatory = $true)][string]$PropertyName,
        [Parameter(Mandatory = $true)][string]$Context
    )

    $property = $Metadata.PSObject.Properties[$PropertyName]
    if ($null -eq $property -or $null -eq $property.Value) {
        throw "$Context is missing required property '$PropertyName'."
    }
    return $property.Value
}

function Assert-AliaVerificationPathOwnership {
    param(
        [Parameter(Mandatory = $true)][string]$RepoRoot,
        [Parameter(Mandatory = $true)][string]$BuildDirPath,
        [Parameter(Mandatory = $true)][string]$Path
    )

    $leaf = Split-Path -Leaf $Path
    if (-not $leaf.Equals('oneapi_verification.json', [System.StringComparison]::OrdinalIgnoreCase)) {
        throw "Verification output file must be named 'oneapi_verification.json': $Path"
    }
    if (-not (Test-AliaPathWithinRoot -Path $Path -Root $BuildDirPath)) {
        throw "Verification output path is outside selected build directory '$BuildDirPath': $Path"
    }
    if (-not (Test-AliaPathWithinRoot -Path $Path -Root $RepoRoot)) {
        throw "Verification output path is outside repository '$RepoRoot': $Path"
    }
    if (Test-Path -LiteralPath $Path -PathType Container) {
        throw "Verification output path is a directory: $Path"
    }
}

function Get-AliaApprovedVerificationPath {
    param(
        [Parameter(Mandatory = $true)][string]$RepoRoot,
        [Parameter(Mandatory = $true)][string]$BuildDirPath,
        [AllowEmptyString()][string]$RequestedOutputPath
    )

    $verificationPath = if ([string]::IsNullOrWhiteSpace($RequestedOutputPath)) {
        Join-Path $BuildDirPath 'oneapi_verification.json'
    }
    else {
        Resolve-AliaPath -RepoRoot $RepoRoot -Path $RequestedOutputPath
    }
    $verificationPath = [System.IO.Path]::GetFullPath($verificationPath)
    Assert-AliaVerificationPathOwnership -RepoRoot $RepoRoot -BuildDirPath $BuildDirPath -Path $verificationPath

    return $verificationPath
}

function Remove-AliaPreviousVerification {
    param([Parameter(Mandatory = $true)][string]$Path)

    if (Test-Path -LiteralPath $Path -PathType Leaf) {
        Remove-Item -LiteralPath $Path -Force
    }
}

function Write-AliaAtomicVerificationJson {
    param(
        [Parameter(Mandatory = $true)][string]$RepoRoot,
        [Parameter(Mandatory = $true)][string]$BuildDirPath,
        [Parameter(Mandatory = $true)][string]$Path,
        [Parameter(Mandatory = $true)]$Data
    )

    $parent = Split-Path -Parent $Path
    Ensure-AliaDirectory -Path $parent
    Assert-AliaVerificationPathOwnership -RepoRoot $RepoRoot -BuildDirPath $BuildDirPath -Path $Path

    $leaf = Split-Path -Leaf $Path
    $tempPath = Join-Path $parent ".$leaf.$([guid]::NewGuid().ToString('N')).tmp"
    $stream = $null
    $writer = $null
    try {
        $stream = [System.IO.FileStream]::new(
            $tempPath,
            [System.IO.FileMode]::CreateNew,
            [System.IO.FileAccess]::Write,
            [System.IO.FileShare]::None
        )
        $writer = [System.IO.StreamWriter]::new($stream, [System.Text.UTF8Encoding]::new($false))
        $writer.Write(($Data | ConvertTo-Json -Depth 16))
        $writer.Flush()
        $stream.Flush($true)
        $writer.Dispose()
        $writer = $null
        $stream = $null

        $null = Get-Content -LiteralPath $tempPath -Raw -Encoding UTF8 | ConvertFrom-Json
        if (Test-Path -LiteralPath $Path) {
            throw "Verification output path appeared concurrently before publication: $Path"
        }
        [System.IO.File]::Move($tempPath, $Path)
    }
    finally {
        if ($null -ne $writer) {
            $writer.Dispose()
        }
        elseif ($null -ne $stream) {
            $stream.Dispose()
        }
        if (Test-Path -LiteralPath $tempPath) {
            Remove-Item -LiteralPath $tempPath -Force
        }
    }
}

function Invoke-AliaStableDependencyInspection {
    param(
        [Parameter(Mandatory = $true)][string]$Executable,
        [Parameter(Mandatory = $true)][string]$ExpectedSyclDll,
        [Parameter(Mandatory = $true)][scriptblock]$DependencyInspector
    )

    $hashBefore = (Get-FileHash -LiteralPath $Executable -Algorithm SHA256).Hash
    $dependenciesText = (& $DependencyInspector $Executable | Out-String)
    $hashAfter = (Get-FileHash -LiteralPath $Executable -Algorithm SHA256).Hash
    if ($hashBefore -ne $hashAfter) {
        throw "Alia executable changed during dependency inspection: '$Executable' (before '$hashBefore', after '$hashAfter')."
    }

    $syclDlls = @(
        [regex]::Matches($dependenciesText, '(?im)^\s+(sycl\d+\.dll)\s*$') |
            ForEach-Object { $_.Groups[1].Value.ToLowerInvariant() } |
            Sort-Object -Unique
    )
    $expected = $ExpectedSyclDll.ToLowerInvariant()
    if ($syclDlls.Count -ne 1 -or $syclDlls[0] -ne $expected) {
        $actual = if ($syclDlls.Count -eq 0) { '<none>' } else { [string]::Join(', ', $syclDlls) }
        throw "SYCL runtime ABI mismatch for '$Executable': expected exactly '$expected', found '$actual'."
    }

    return [pscustomobject]@{
        dependencies     = @($syclDlls)
        executableSha256 = $hashAfter
    }
}

function Invoke-AliaStableProxyDependencyInspection {
    param(
        [Parameter(Mandatory = $true)][string]$Proxy,
        [Parameter(Mandatory = $true)][scriptblock]$DependencyInspector
    )

    $hashBefore = (Get-FileHash -LiteralPath $Proxy -Algorithm SHA256).Hash
    $dependenciesText = (& $DependencyInspector $Proxy | Out-String)
    $hashAfter = (Get-FileHash -LiteralPath $Proxy -Algorithm SHA256).Hash
    if ($hashBefore -ne $hashAfter) {
        throw "Alia proxy changed during dependency inspection: '$Proxy' (before '$hashBefore', after '$hashAfter')."
    }

    $forbidden = @(
        [regex]::Matches(
            $dependenciesText,
            '(?im)^\s*((?:sycl.*|dnnl|tbb.*|umf|ur_.*|libmmd.*|OpenCL|intelocl64|common_clang64|xptifw|libhwloc-.*|tcm)\.dll)\s*$') |
            ForEach-Object { $_.Groups[1].Value.ToLowerInvariant() } |
            Sort-Object -Unique
    )
    if ($forbidden.Count -ne 0) {
        throw "AliaShared.dll has forbidden oneAPI imports: $([string]::Join(', ', $forbidden))."
    }

    return [pscustomobject]@{
        dependencies = @()
        sha256        = $hashAfter
    }
}

function Assert-AliaReleaseRootLayout {
    param([Parameter(Mandatory = $true)][string]$ReleaseRoot)

    $allowedFiles = [System.Collections.Generic.HashSet[string]]::new(
        [System.StringComparer]::OrdinalIgnoreCase)
    $null = $allowedFiles.Add('AliaShared.dll')
    $allowedDirectories = [System.Collections.Generic.HashSet[string]]::new(
        [System.StringComparer]::OrdinalIgnoreCase)
    $null = $allowedDirectories.Add('alia_runtime')

    foreach ($entry in (Get-ChildItem -LiteralPath $ReleaseRoot -Force)) {
        if ($entry.PSIsContainer) {
            if (-not $allowedDirectories.Contains($entry.Name)) {
                throw "Unexpected release root directory '$($entry.Name)'; only 'alia_runtime' is allowed."
            }
        }
        elseif (-not $allowedFiles.Contains($entry.Name)) {
            throw "Unexpected release root file '$($entry.Name)'; only 'AliaShared.dll' is allowed."
        }
    }
}

function Get-AliaDumpbinPath {
    param([Parameter(Mandatory = $true)][string]$BuildDirPath)

    $command = Get-Command 'dumpbin.exe' -CommandType Application -ErrorAction SilentlyContinue |
        Select-Object -First 1
    if ($null -ne $command) {
        return $command.Source
    }

    $candidates = [System.Collections.Generic.List[string]]::new()
    if (-not [string]::IsNullOrWhiteSpace($env:VCToolsInstallDir)) {
        $candidates.Add((Join-Path $env:VCToolsInstallDir 'bin\Hostx64\x64\dumpbin.exe'))
    }
    $cachePath = Join-Path $BuildDirPath 'CMakeCache.txt'
    if (Test-Path -LiteralPath $cachePath -PathType Leaf) {
        $linkerLine = Get-Content -LiteralPath $cachePath |
            Where-Object { $_ -match '^CMAKE_LINKER:FILEPATH=' } |
            Select-Object -First 1
        if ($null -ne $linkerLine) {
            $linkerPath = $linkerLine.Substring($linkerLine.IndexOf('=') + 1)
            $candidates.Add((Join-Path (Split-Path -Parent $linkerPath) 'dumpbin.exe'))
        }
    }
    foreach ($candidate in $candidates) {
        if (Test-Path -LiteralPath $candidate -PathType Leaf) {
            return [System.IO.Path]::GetFullPath($candidate)
        }
    }
    throw 'dumpbin.exe was not found on PATH, under VCToolsInstallDir, or beside CMAKE_LINKER.'
}

function Invoke-AliaOneApiBuildVerification {
    param(
        [Parameter(Mandatory = $true)][string]$BuildDir,
        [Parameter(Mandatory = $true)][string]$OneApiStack,
        [string]$OneApiStacksFile = 'perf\oneapi-stacks.json',
        [string]$OutputPath = '',
        [scriptblock]$DependencyInspector,
        [string]$RepoRoot = ''
    )

    $repoRoot = if ([string]::IsNullOrWhiteSpace($RepoRoot)) {
        [System.IO.Path]::GetFullPath($PSScriptRoot)
    }
    else {
        [System.IO.Path]::GetFullPath($RepoRoot)
    }
    $buildDirPath = Resolve-AliaPath -RepoRoot $repoRoot -Path $BuildDir
    $verificationPath = Get-AliaApprovedVerificationPath `
        -RepoRoot $repoRoot `
        -BuildDirPath $buildDirPath `
        -RequestedOutputPath $OutputPath
    Remove-AliaPreviousVerification -Path $verificationPath

    if (-not (Test-Path -LiteralPath $buildDirPath -PathType Container)) {
        throw "Build directory not found: $buildDirPath"
    }

    $buildInfoPath = Join-Path $buildDirPath 'build_info.json'
    if (-not (Test-Path -LiteralPath $buildInfoPath -PathType Leaf)) {
        throw "Build info file not found: $buildInfoPath"
    }

    $releaseRoot = Join-Path $buildDirPath 'Release\bin'
    $runtimeDir = Join-Path $releaseRoot 'alia_runtime'
    $proxy = Join-Path $releaseRoot 'AliaShared.dll'
    $worker = Join-Path $runtimeDir 'AliaWorker.exe'
    $exe = Join-Path $runtimeDir 'Alia.exe'

    $buildInfo = Read-AliaJsonFile -Path $buildInfoPath
    $schemaProperty = if ($null -eq $buildInfo) { $null } else { $buildInfo.PSObject.Properties['schemaVersion'] }
    if ($null -eq $schemaProperty) {
        throw "Unsupported build info schema in '$buildInfoPath': <missing>"
    }
    if ($schemaProperty.Value -ne 2) {
        throw "Unsupported build info schema in '$buildInfoPath': $($schemaProperty.Value)"
    }

    $config = Get-AliaOneApiStackConfig -RepoRoot $repoRoot -Path $OneApiStacksFile
    $stack = Get-AliaOneApiStack -Config $config -Name $OneApiStack

    Assert-AliaBuildInfoMatchesOneApiStack -BuildDir $buildDirPath -Stack $stack
    Assert-AliaCMakeCacheMatchesOneApiStack -BuildDir $buildDirPath -Stack $stack -RequireValues

    foreach ($artifactPath in @($proxy, $worker, $exe)) {
        if (-not (Test-Path -LiteralPath $artifactPath -PathType Leaf)) {
            throw "Staged release artifact not found: $artifactPath"
        }
    }
    foreach ($forbiddenRootExecutable in @('AliaWorker.exe', 'Alia.exe')) {
        $candidate = Join-Path $releaseRoot $forbiddenRootExecutable
        if (Test-Path -LiteralPath $candidate) {
            throw "Runtime executable must be staged below alia_runtime, not beside the proxy: $candidate"
        }
    }
    Assert-AliaReleaseRootLayout -ReleaseRoot $releaseRoot

    $oneApiProperty = $buildInfo.PSObject.Properties['oneApi']
    if ($null -eq $oneApiProperty -or $null -eq $oneApiProperty.Value) {
        throw "Build info '$buildInfoPath' is missing oneApi metadata."
    }
    $buildOneApi = $oneApiProperty.Value

    $stackEnvironment = Get-AliaOneApiStackEnvironment -Stack $stack
    Set-AliaProcessEnvironment -Environment $stackEnvironment
    $currentMetadata = Get-AliaOneApiStackMetadata -Stack $stack

    foreach ($propertyName in @('name', 'role', 'compilerVersion', 'dnnlVersion', 'tbbVersion')) {
        $recorded = [string](Get-RequiredOneApiMetadataValue -Metadata $buildOneApi -PropertyName $propertyName -Context 'Build info oneApi metadata')
        $current = [string](Get-RequiredOneApiMetadataValue -Metadata $currentMetadata -PropertyName $propertyName -Context 'Current oneAPI stack metadata')
        if (-not $recorded.Equals($current, [System.StringComparison]::Ordinal)) {
            throw "Build info oneApi metadata mismatch for '$propertyName': recorded '$recorded', current '$current'."
        }
    }

    foreach ($propertyName in @('compilerPath', 'dnnlRoot', 'tbbRoot', 'umfRoot')) {
        $recorded = [string](Get-RequiredOneApiMetadataValue -Metadata $buildOneApi -PropertyName $propertyName -Context 'Build info oneApi metadata')
        $current = [string](Get-RequiredOneApiMetadataValue -Metadata $currentMetadata -PropertyName $propertyName -Context 'Current oneAPI stack metadata')
        $recordedKey = Get-AliaWindowsPathKey -Path $recorded
        $currentKey = Get-AliaWindowsPathKey -Path $current
        if (-not $recordedKey.Equals($currentKey, [System.StringComparison]::OrdinalIgnoreCase)) {
            throw "Build info oneApi metadata mismatch for '$propertyName': recorded '$recorded', current '$current'."
        }
    }

    $recordedSyclDll = [string](Get-RequiredOneApiMetadataValue -Metadata $buildOneApi -PropertyName 'expectedSyclDll' -Context 'Build info oneApi metadata')
    $currentSyclDll = [string](Get-RequiredOneApiMetadataValue -Metadata $currentMetadata -PropertyName 'expectedSyclDll' -Context 'Current oneAPI stack metadata')
    if (-not $recordedSyclDll.Equals($currentSyclDll, [System.StringComparison]::OrdinalIgnoreCase)) {
        throw "Build info oneApi metadata mismatch for 'expectedSyclDll': recorded '$recordedSyclDll', current '$currentSyclDll'."
    }

    $recordedLegacy = Get-RequiredOneApiMetadataValue -Metadata $buildOneApi -PropertyName 'allowLegacyCompiler' -Context 'Build info oneApi metadata'
    $currentLegacy = Get-RequiredOneApiMetadataValue -Metadata $currentMetadata -PropertyName 'allowLegacyCompiler' -Context 'Current oneAPI stack metadata'
    if ($recordedLegacy -isnot [bool] -or $currentLegacy -isnot [bool] -or $recordedLegacy -ne $currentLegacy) {
        throw "Build info oneApi metadata mismatch for 'allowLegacyCompiler': recorded '$recordedLegacy', current '$currentLegacy'."
    }

    if ($null -eq $DependencyInspector) {
        $dumpbinPath = Get-AliaDumpbinPath -BuildDirPath $buildDirPath
        $DependencyInspector = {
            param([Parameter(Mandatory = $true)][string]$Executable)

            $output = (& $dumpbinPath /dependents $Executable 2>&1 | Out-String)
            $dumpbinExitCode = $LASTEXITCODE
            if ($dumpbinExitCode -ne 0) {
                $diagnostic = Get-AliaBoundedDiagnosticText -Text $output
                throw "dumpbin /dependents failed for '$Executable' with exit code $dumpbinExitCode. Output: $diagnostic"
            }
            return $output
        }
    }

    $inspection = Invoke-AliaStableDependencyInspection `
        -Executable $exe `
        -ExpectedSyclDll $currentSyclDll `
        -DependencyInspector $DependencyInspector
    $workerInspection = Invoke-AliaStableDependencyInspection `
        -Executable $worker `
        -ExpectedSyclDll $currentSyclDll `
        -DependencyInspector $DependencyInspector
    $proxyInspection = Invoke-AliaStableProxyDependencyInspection `
        -Proxy $proxy `
        -DependencyInspector $DependencyInspector

    $payload = [ordered]@{
        schemaVersion    = 1
        verifiedAtUtc    = (Get-Date).ToUniversalTime().ToString('o')
        buildDir         = $buildDirPath
        stack            = $buildOneApi
        dependencies     = @($inspection.dependencies)
        executableSha256 = $inspection.executableSha256
        artifacts        = @(
            [ordered]@{
                role         = 'cli'
                relativePath = 'alia_runtime/Alia.exe'
                dependencies = @($inspection.dependencies)
                sha256       = $inspection.executableSha256
            },
            [ordered]@{
                role         = 'worker'
                relativePath = 'alia_runtime/AliaWorker.exe'
                dependencies = @($workerInspection.dependencies)
                sha256       = $workerInspection.executableSha256
            },
            [ordered]@{
                role         = 'proxy'
                relativePath = 'AliaShared.dll'
                dependencies = @($proxyInspection.dependencies)
                sha256       = $proxyInspection.sha256
            }
        )
    }
    Write-AliaAtomicVerificationJson -RepoRoot $repoRoot -BuildDirPath $buildDirPath -Path $verificationPath -Data $payload

    Write-Host "Verification PASS: $OneApiStack worker -> $($workerInspection.dependencies[0]); proxy -> isolated"
}

Invoke-AliaOneApiBuildVerification @PSBoundParameters
