# Build C++20 AlphaZero engines (standard IEEE-754 & -ffast-math variant)
$ErrorActionPreference = "Stop"
$env:PATH = "C:\msys64\mingw64\bin;" + $env:PATH

$cppDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$buildDir = Join-Path $cppDir "build"
New-Item -ItemType Directory -Force -Path $buildDir | Out-Null

$src = Join-Path $cppDir "main.cpp"
$exeStd = Join-Path $buildDir "alphazero_cpp.exe"
$exeFast = Join-Path $buildDir "alphazero_cpp_fastmath.exe"

Write-Host "Compiling C++20 (IEEE-754: -O3 -march=native)..."
& g++ -O3 -std=c++20 -march=native -Wall -Wextra -o $exeStd $src
if ($LASTEXITCODE -ne 0) { throw "C++ standard build failed" }

Write-Host "Compiling C++20 (-ffast-math: -O3 -march=native -ffast-math)..."
& g++ -O3 -std=c++20 -march=native -ffast-math -Wall -Wextra -o $exeFast $src
if ($LASTEXITCODE -ne 0) { throw "C++ fastmath build failed" }

Write-Host "Built successfully:"
Write-Host "  $exeStd"
Write-Host "  $exeFast"
