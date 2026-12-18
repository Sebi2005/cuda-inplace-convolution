param(
    [string]$Executable = "",
    [int]$Runs = 10
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$culture = [System.Globalization.CultureInfo]::InvariantCulture

if ($Runs -lt 1) {
    throw "Runs must be positive."
}

# If no executable was specified, find the newest one
# inside a Release build directory.
if ([string]::IsNullOrWhiteSpace($Executable)) {
    $candidate = Get-ChildItem `
            -Path . `
            -Filter "CUDAConvolution.exe" `
            -File `
            -Recurse |
            Where-Object {
                $_.DirectoryName -match '(?i)release'
            } |
            Sort-Object LastWriteTime -Descending |
            Select-Object -First 1

    if ($null -eq $candidate) {
        throw "No Release executable found. Build Release or use -Executable with its path."
    }

    $Executable = $candidate.FullName
}

if (!(Test-Path -LiteralPath $Executable -PathType Leaf)) {
    throw "Executable not found: $Executable"
}

$Executable = (Resolve-Path -LiteralPath $Executable).Path

Write-Host "Executable: $Executable"

if (!(Test-Path -LiteralPath ".\date.txt" -PathType Leaf)) {
    throw "date.txt was not found."
}

# Read only the matrix dimensions.
$header = Get-Content -LiteralPath ".\date.txt" -TotalCount 1
$dimensions = $header.Trim() -split '\s+'

if ($dimensions.Count -ne 2) {
    throw "Invalid dimension line in date.txt."
}

$n = [int]$dimensions[0]
$m = [int]$dimensions[1]

if ($n -lt 1 -or $m -lt 1) {
    throw "Matrix dimensions must be positive."
}

$resultsFile = ".\results_cuda.csv"
$runsFile = ".\runs_cuda.csv"

# Keep existing measurements.
$existingResults = @()

if (Test-Path -LiteralPath $resultsFile) {
    $existingResults = @(Import-Csv -LiteralPath $resultsFile)
}

# Reduced set: sequential plus three CUDA configurations.
$configurations = @(
    [pscustomobject]@{
        Variant = "sequential"
        ThreadsPerBlock = 0
        Bands = 0
    }
)

foreach ($threads in @(128, 256, 512)) {
    $configurations += [pscustomobject]@{
        Variant = "cuda_bands"
        ThreadsPerBlock = $threads
        Bands = [Math]::Min(32, $n)
    }
}

# Identify configurations that already have a complete average.
$pendingConfigurations = @()
$sequentialAverage = 0.0

foreach ($configuration in $configurations) {
    $completed = $existingResults |
            Where-Object {
                [int]$_.N -eq $n -and
                        [int]$_.M -eq $m -and
                        [int]$_.Kernel -eq 3 -and
                        $_.Variant -eq $configuration.Variant -and
                        [int]$_.ThreadsPerBlock -eq $configuration.ThreadsPerBlock -and
                        [int]$_.Bands -eq $configuration.Bands -and
                        [int]$_.Runs -eq $Runs
            } |
            Select-Object -Last 1

    if ($null -ne $completed) {
        if ($configuration.Variant -eq "sequential") {
            $sequentialAverage = [double]::Parse(
                    $completed.Average_ms,
                    $culture
            )

            if ($sequentialAverage -le 0) {
                throw "Invalid saved sequential average."
            }
        }

        Write-Host (
        "Skipping completed: {0}, threads/block={1}, bands={2}" -f
        $configuration.Variant,
        $configuration.ThreadsPerBlock,
        $configuration.Bands
        )
    }
    else {
        $pendingConfigurations += $configuration
    }
}

if ($pendingConfigurations.Count -eq 0) {
    Write-Host "All selected configurations are already complete for $n x $m."
    return
}

Write-Host ""
Write-Host "Matrix: $n x $m"
Write-Host "Pending configurations: $($pendingConfigurations.Count)"
Write-Host "Executions per configuration: $Runs"
Write-Host "Remaining measured executions: $($pendingConfigurations.Count * $Runs)"

# Generate the reference once before the measurement loops.
Remove-Item ".\reference.txt" -ErrorAction SilentlyContinue

$referenceOutput = & $Executable reference
$referenceExitCode = $LASTEXITCODE

if ($referenceExitCode -ne 0) {
    $referenceOutput | ForEach-Object { Write-Host $_ }
    throw "Reference generation failed."
}

if (!(Test-Path -LiteralPath ".\reference.txt" -PathType Leaf)) {
    throw "Reference file was not created."
}

Write-Host "Reference generated."

foreach ($configuration in $pendingConfigurations) {
    $variant = $configuration.Variant
    $threads = $configuration.ThreadsPerBlock
    $bands = $configuration.Bands

    Write-Host ""
    Write-Host "$variant | Threads/block: $threads | Bands: $bands"

    $total = 0.0

    for ($run = 1; $run -le $Runs; $run++) {
        Remove-Item ".\output.txt" -ErrorAction SilentlyContinue

        $arguments = @($variant)

        if ($variant -eq "cuda_bands") {
            $arguments += [string]$threads
            $arguments += [string]$bands
        }

        $programOutput = @(& $Executable @arguments)
        $exitCode = $LASTEXITCODE

        if ($exitCode -ne 0) {
            $programOutput | ForEach-Object { Write-Host $_ }
            throw "Execution failed: $variant, run $run."
        }

        if (!(Test-Path -LiteralPath ".\output.txt" -PathType Leaf)) {
            throw "Output file was not created."
        }

        # Main compares the complete output with the reference.
        if ($programOutput -notcontains "Result matches the reference.") {
            throw "Correctness confirmation missing: $variant, run $run."
        }

        $timeLines = @(
        $programOutput | Where-Object {
            $_ -match '^Computation time:\s*'
        }
        )

        if ($timeLines.Count -ne 1) {
            throw "Expected exactly one computation time."
        }

        $pattern = '^Computation time:\s*([0-9]+(?:\.[0-9]+)?)\s*ms\s*$'

        if ($timeLines[0] -notmatch $pattern) {
            throw "Invalid time format: $($timeLines[0])"
        }

        $time = [double]::Parse($Matches[1], $culture)

        if ($time -le 0) {
            throw "Measured time must be positive."
        }

        $total += $time

        # Save every completed execution immediately.
        [pscustomobject]@{
            N = $n
            M = $m
            Kernel = 3
            Variant = $variant
            ThreadsPerBlock = $threads
            Bands = $bands
            Run = $run
            Time_ms = $time.ToString("F6", $culture)
        } | Export-Csv `
                -Path $runsFile `
                -NoTypeInformation `
                -Append `
                -Encoding UTF8

        Write-Host (
        "Run {0}/{1}: {2} ms | Correct" -f
        $run,
        $Runs,
        $time.ToString("F6", $culture)
        )
    }

    $average = $total / $Runs

    if ($variant -eq "sequential") {
        $sequentialAverage = $average
    }

    if ($sequentialAverage -le 0) {
        throw "A valid sequential baseline is required."
    }

    $speedup = $sequentialAverage / $average

    # Save the average after all executions finish.
    [pscustomobject]@{
        N = $n
        M = $m
        Kernel = 3
        Variant = $variant
        ThreadsPerBlock = $threads
        Bands = $bands
        Runs = $Runs
        Average_ms = $average.ToString("F6", $culture)
        Speedup = $speedup.ToString("F6", $culture)
    } | Export-Csv `
            -Path $resultsFile `
            -NoTypeInformation `
            -Append `
            -Encoding UTF8

    Write-Host (
    "Average: {0} ms | Speedup: {1}" -f
    $average.ToString("F6", $culture),
    $speedup.ToString("F6", $culture)
    )
}

Write-Host ""
Write-Host "Finished. Results saved to results_cuda.csv."