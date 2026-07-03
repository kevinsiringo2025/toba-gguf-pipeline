param(
    [string]$Model = "",
    [string]$Prompt = "",
    [int]$MaxTokens = 300,
    [double]$Temp = 0.4,
    [int]$TopK = 30,
    [double]$TopP = 0.85,
    [double]$RepeatPenalty = 1.2,
    [int]$RepeatLastN = 128,
    [int]$Seed = -1
)

$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = Split-Path -Parent $ScriptDir
$ReleaseCli = Join-Path $RepoRoot "release\toba_GGUF_Inference\bin\windows\llama-cli.exe"
$RuntimeCli = Join-Path $RepoRoot "runtime\llama.cpp\build\bin\Release\llama-cli.exe"
$Template = Join-Path $RepoRoot "templates\sft_chat_template.jinja"

if (Test-Path -LiteralPath $ReleaseCli) {
    $Cli = $ReleaseCli
} else {
    $Cli = $RuntimeCli
}

if ([string]::IsNullOrWhiteSpace($Model)) {
    $ReleaseModel = Join-Path $RepoRoot "release\toba_GGUF_Inference\models\toba_multilang_1.2b-Q4_K_M.gguf"
    if (Test-Path -LiteralPath $ReleaseModel) {
        $ModelPath = $ReleaseModel
    } else {
        $ModelPath = Join-Path $RepoRoot "models\gguf\q4\toba-gpt2-engram-sft-new-Q4_K_M.gguf"
    }
} elseif ([System.IO.Path]::IsPathRooted($Model)) {
    $ModelPath = $Model
} else {
    $ModelPath = Join-Path $RepoRoot $Model
}

if (-not (Test-Path -LiteralPath $Cli)) {
    throw "llama-cli.exe tidak ditemukan: $Cli"
}

if (-not (Test-Path -LiteralPath $ModelPath)) {
    throw "Model GGUF tidak ditemukan: $ModelPath"
}

if (-not (Test-Path -LiteralPath $Template)) {
    throw "Chat template tidak ditemukan: $Template"
}

function Invoke-TobaChat {
    param([Parameter(Mandatory = $true)][string]$Question)

    & $Cli `
        -m $ModelPath `
        --conversation `
        --single-turn `
        --jinja `
        --chat-template-file $Template `
        -p $Question `
        -n $MaxTokens `
        --temp $Temp `
        --top-k $TopK `
        --top-p $TopP `
        --repeat-penalty $RepeatPenalty `
        --repeat-last-n $RepeatLastN `
        -s $Seed `
        --no-display-prompt `
        --simple-io `
        --color off `
        --log-disable
}

if (-not [string]::IsNullOrWhiteSpace($Prompt)) {
    Invoke-TobaChat -Question $Prompt
    exit $LASTEXITCODE
}

while ($true) {
    $Question = Read-Host "User"
    if ([string]::IsNullOrWhiteSpace($Question)) {
        continue
    }

    $Command = $Question.Trim().ToLowerInvariant()
    if ($Command -in @("/exit", "exit", "quit")) {
        break
    }

    Write-Host "Assistant:" -NoNewline
    Invoke-TobaChat -Question $Question
    Write-Host ""
}
