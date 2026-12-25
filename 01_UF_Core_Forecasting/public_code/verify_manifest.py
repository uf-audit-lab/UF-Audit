from pathlib import Path
import hashlib,json
root=Path(__file__).resolve().parents[1]
manifest=json.loads((root/'metadata/file_manifest.json').read_text(encoding='utf-8'))
for item in manifest['files']:
    path=(root/item['path']).resolve()
    assert path.is_relative_to(root),item['path']
    assert hashlib.sha256(path.read_bytes()).hexdigest()==item['sha256'],item['path']
print(json.dumps({'status':'PASS','files_sha256_verified':len(manifest['files']),'scope':'sha256_manifest_integrity_verified'}))
