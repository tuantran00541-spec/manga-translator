import sys
sys.path.insert(0, "/home/hatch/workspace/translator-project-lama-20261228/wt")
from app.ai_providers import resolve_provider
from app.translation.reader_first import ReaderFirstClient, _parse_translations
provider = resolve_provider("fpt")
client = ReaderFirstClient(provider, "Qwen4-35B-A3B", "k", target_lang="vi", workers=1)
replies = [
    {"translations": [{"id": 81, "text": "Rồi lúc họ放松 quay lại, sẽ có quái vật ngay sau lưng họ."}]},
    {"translations": [{"id": 81, "text": "Rồi lúc họ放松 quay lại, sẽ có quái vật ngay sau lưng họ."}]},
]
def fake(messages, **kw):
    data = replies.pop(0)
    return data, str(data), {}, None
client._call_chat_json = fake
chunk = [{"id": 81, "src": "THEN WHEN THEY RELAX AND TURN AROUND, THERE'S A MONSTER RIGHT BEHIND THEM.", "kind": "speech"}]
out, _ = client._translate_script_chunk(chunk, story_notes="", existing_setting=None,
    known_characters={}, known_address={}, known_glossary={})
print("parsed:", _parse_translations(out))
assert 81 not in _parse_translations(out), "LEAK KEPT after failed repair"
print("PASS leak dropped for rescue")
