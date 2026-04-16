import os

for root, dirs, files in os.walk("dataset"):
    print("📁", root)
    if len(files) > 0:
        print("   sample files:", files[:3])
    print()

print("ZIP exists:", os.path.exists(zip_path))