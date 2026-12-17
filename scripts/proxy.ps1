# Network proxy used by Windows build/download scripts.
# Remove or edit these lines if your machine can reach the internet directly.
$env:HTTP_PROXY = "http://192.168.3.3:8090"
$env:HTTPS_PROXY = "http://192.168.3.3:8090"
$env:NO_PROXY = "127.0.0.1,localhost,::1"
