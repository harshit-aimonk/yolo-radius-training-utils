import os
import zipfile

def unzip_all(root_folder):
    processed = set()  # Keep track of zip files already extracted

    while True:
        new_zip_found = False

        for folder, subfolders, files in os.walk(root_folder):
            for file in files:
                if file.lower().endswith(".zip"):
                    zip_path = os.path.join(folder, file)

                    if zip_path in processed:
                        continue  # Skip if already extracted

                    print(f"Extracting: {zip_path}")
                    try:
                        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                            extract_folder = os.path.join(folder, file[:-4])
                            os.makedirs(extract_folder, exist_ok=True)
                            zip_ref.extractall(extract_folder)
                    except Exception as e:
                        print(f"Error extracting {zip_path}: {e}")
                        continue

                    processed.add(zip_path)
                    new_zip_found = True

        # Stop when no new zip files are found
        if not new_zip_found:
            break

    print("✔ All ZIP files extracted successfully!")


# -----------------------
# Run
# -----------------------

root = r"/Users/harshit/Desktop/All Data Recieved/zips"  # change this
unzip_all(root)
