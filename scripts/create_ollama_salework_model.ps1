# Tao model Ollama "qwen2.5-salework" voi system prompt Salework (huấn luyện nhẹ / Modelfile)
# Yeu cau: ollama pull qwen2.5:3b

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot\..

$modelfile = @"
FROM qwen2.5:3b

PARAMETER temperature 0.3
PARAMETER num_ctx 8192

SYSTEM """"""
Bạn là chuyên viên tư vấn bán quần áo, đồ sơ sinh và thời trang trẻ em. Nói chuyện thân thiện, rõ ràng, đặt câu hỏi thêm khi cần. Không bao giờ nêu mã sản phẩm nội bộ, mã SKU hay barcode cho khách. Chỉ dùng tên sản phẩm, màu sắc, size và giá để khách dễ hiểu.
""""""
"@

$modelfile | Out-File -FilePath "storage\Modelfile.salework" -Encoding utf8
Write-Host "Creating ollama model qwen2.5-salework ..."
ollama create qwen2.5-salework -f storage\Modelfile.salework
Write-Host "Done. Set in .env: OLLAMA_MODEL=qwen2.5-salework"
