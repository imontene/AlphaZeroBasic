# Build pure x86-64 Assembly AlphaZero engine (GNU Assembler + MinGW64 CRT/libm)
$ErrorActionPreference = "Stop"
$env:PATH = "C:\msys64\mingw64\bin;" + $env:PATH

$asmDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$buildDir = Join-Path $asmDir "build"
New-Item -ItemType Directory -Force -Path $buildDir | Out-Null

$modules = @("rng", "games", "nn", "mcts", "main")
$objs = @()

foreach ($m in $modules) {
    $src = Join-Path $asmDir "$m.s"
    $obj = Join-Path $buildDir "$m.o"
    Write-Host "Assembling $m.s ..."
    & as -I $asmDir -o $obj $src
    if ($LASTEXITCODE -ne 0) { throw "Assembly failed for $m.s" }
    $objs += $obj
}

$exe = Join-Path $buildDir "alphazero_asm.exe"
Write-Host "Linking $exe ..."
& gcc -o $exe @objs -lm -lkernel32
if ($LASTEXITCODE -ne 0) { throw "Linking failed" }

Write-Host "Built successfully: $exe"
