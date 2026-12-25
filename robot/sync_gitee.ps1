# 每天定时把本仓库的改动提交并同步到 Gitee
$repo   = $PSScriptRoot
$remote = 'gitee'
$branch = 'master'
$log    = Join-Path $repo '.git\sync-gitee.log'

function Write-Log($msg) {
    $line = '[{0}] {1}' -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $msg
    Add-Content -Path $log -Value $line -Encoding UTF8
}

Set-Location $repo

$changes = git status --porcelain 2>&1 | Out-String
if ($changes.Trim().Length -gt 0) {
    git add -A 2>&1 | Out-Null
    git commit -m ("auto-sync: " + (Get-Date -Format 'yyyy-MM-dd HH:mm')) 2>&1 | Out-Null
    if ($LASTEXITCODE -eq 0) {
        Write-Log '已提交本地改动'
    } else {
        Write-Log "提交失败 exit=$LASTEXITCODE"
    }
} else {
    Write-Log '无待提交改动'
}

git push $remote "HEAD:$branch" 2>&1 | Out-Null
if ($LASTEXITCODE -eq 0) {
    Write-Log "已同步到 Gitee $branch"
} else {
    Write-Log "推送失败 exit=$LASTEXITCODE，请检查网络或凭据"
}
