Param(
    [string]$Config = "configs/default.yaml",
    [string]$RunName = "",
    [switch]$RecordVideo
)

$argsList = @("train.py", "--config", $Config)
if ($RunName -ne "") {
    $argsList += @("--run-name", $RunName)
}
if ($RecordVideo.IsPresent) {
    $argsList += "--record-video"
}

python @argsList
