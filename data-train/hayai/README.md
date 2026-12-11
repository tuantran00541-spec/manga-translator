# Hayai data
- `hayai-dataset-v1v2.zip`: 844 cặp clean (v1 324 + v2 520), mỗi cặp input/mask/gt. Backgrounds: flat_white 195, screentone 186, busy 180, gradient 170, photo_like 97, flat_black 16.
- Judge Gemini 3.5-flash-lite, agreement 89,7%; rubric v1.3 keep total ≥7,0.
- ft2 là checkpoint tốt nhất (thắng LaMa 6/6 app-harness); train thêm trên 844 cặp chạm trần — cần target Agnes-clean thật.
