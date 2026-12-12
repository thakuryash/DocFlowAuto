# DocFlow Auto

Offline Windows desktop app that prepares photographed or scanned documents for a government portal upload. It crops the page out of the background, turns sideways pages upright, evens out lighting, and writes PDFs and JPEGs under the portal size limits. From an ST self-declaration it also saves the printed portrait as `Passport_Photo.jpg`.

Nothing is uploaded. There is no cloud API, no telemetry, and no automatic form submission. Original files are only read.

## What you do

1. Open a folder of JPG, JPEG, PNG, WEBP, or PDF scans, or drop the folder on the window. A large folder is counted first, without opening every picture. The list then shows **20 files at a time**. The line under the list says which batch is on screen, how many files are in the folder, and how many were skipped. **Skipped files** lists why: the type is not supported, the file is empty, it is larger than 80 MB, or it could not be read. Files inside a `Processed` folder are left out and counted, not opened. **Next batch** loads the following 20. A long PDF continues in the next batch instead of opening every page at once. **Open folder** starts a new list. The previous export stays in its own `Processed` folder. **New batch** clears the list without picking a folder. **Add files** adds pages to the list already on screen. None of these delete the scans.
2. Press **Process batch**. That handles the files on screen, not the whole folder. Each page is classified, cropped, and shown next to the original. **Edit** is the working view: the file list is on the left, the crop is the large center, and **Picture** and **Page adjustments** collapse down the right side. **Preview all** shows the batch on screen before you export. **Maximize** on a processed page opens it large in that same tab. **Back to all pages** returns to the grid. **Previous** and **Next** move through the processed pages. Click **Edit this page** to jump back to it. Export a batch before you leave it if you need those files. The originals stay on disk.
3. Correct anything the app was not sure about:
   - Choose the document type in the table. A page stays **Unknown** until a filename hint or a strong local keyword match is one-sided.
   - On **Edit**, the crop box starts on the whole picture, even when this page was processed before. Drag a handle if you want a different crop. While a handle is moving, a round zoom lens appears beside it and shows that spot about three times larger. The lens goes away when you let go. Drag the photo itself to slide it under the crop. **Process batch** without that drag still uses the automatic page crop. Then press **Reprocess selected** when you did drag. That button is on the top bar, directly above the crop, and at the top of **Page adjustments**.
   - Rotate left or right if a page is still sideways.
4. Uncheck **Keep** on a duplicate you do not want. **Select all** checks every row. **Remove all** clears every Keep box so export skips them. The rows stay in the list, and originals are never deleted.
5. Use **Picture** when the passport crop is still wrong. Choose **Passport photo**, then set brightness, contrast, color amount, hue, and saturation. **Left**, **Right**, **Top**, and **Bottom** remove that many pixels from each edge. **Flip horizontal** and **Flip vertical** mirror it. **Resize** can stay on the original pixels, use a percent, or take a custom width and height. **Lock aspect ratio** keeps 35:45 while you type the width. The number under the photo is the JPEG size. Press **Apply picture** for the same tools on the whole page. **Compress** chooses **Document** (the portal limits) or **Web page** (a smaller file, long edge 1600, JPEG at most 100000 bytes, PDF at most 500000).
6. For an Aadhaar card, process the two sides, keep those two rows, and press **Preview Aadhaar one page**. The combined page opens in **Preview all** immediately, front on top and back on the bottom. You do not have to export to see it. **Swap front and back** if the lower row should be the front, then press the preview button again. **Use separate pages** exports them as two files. Export writes the combined page to `Processed/JPGs/Aadhaar_front_and_back.jpg` and `Processed/PDFs/Aadhaar_front_and_back.pdf`.
7. Press **Export**. Files land in a `Processed` folder inside the folder you opened:

```
Processed/
  PDFs/    Aadhaar.pdf, Bonafide.pdf, Self_Declaration.pdf, Parivar_Register.pdf, ALLPDF.pdf
  JPGs/    the same names as JPEG, when that option is on
  Photo/   Passport_Photo.jpg
  processing_report.json
  processing_report.csv
```

`ALLPDF.pdf` is every exported PDF, in filename order, kept as its own pages inside one file. The separate PDFs stay next to it. Re-export replaces `ALLPDF.pdf` rather than adding another copy.

The report lists the file name you chose, the page number, the document type, the measured output size, and warnings. It does not list identity numbers or the text read from the page.

**Photo edit** is a separate tab for one JPEG, PNG, or PDF page. It does not replace the batch. Open a file there, pick a PDF page from the thumbnails, and edit that page as an image. The original file is never written.

- **Crop** moves the eight handles to change the window. Drag the photo to slide it under the frame.
- **Resize** uses the same handles to scale the photo. **Free**, **Square**, and **Passport** set the shape. The passport ratio boxes are the crop preset (35:45 unless you change them).
- **Photo Zoom** scales the picture inside the frame and changes the exported crop. **Canvas Zoom** only magnifies the workspace. Fit to View, 100%, the slider, and +/− are canvas zoom. The wheel is canvas zoom. Alt+wheel is photo zoom.
- Double-click the photo with the left button to open **Size & Position**. Those numbers are document pixels, so canvas zoom does not change them.
- Rotate, straighten, flip, brightness, contrast, and colour stay undoable. **Apply Crop** keeps the window. **Cancel Crop** returns to the window from when Crop was selected. **Reset** restores the photo you opened. PNG transparency stays until a JPEG or PDF export flattens it onto the background colour you pick.

**WordArt** is its own tab. Type the word, set the font, size, bold, italic, colour, outline, shadow, alignment, and rotation, then drag the word or its eight handles. The wheel zooms the canvas only. Export PNG, JPG, or PDF. A transparent page stays transparent in PNG.

Export from either tab asks for width, height, and a maximum file size before it writes. The presets start at PDF 1 MB, JPG 200 KB, and passport JPG 10 KB at 350×450, and the cells are editable. Measure shows the real dimensions and file size. If the file cannot fit at those pixels and an acceptable quality, the dialog says so and does not save. Canvas zoom is not part of the file. A JPEG of a transparent picture uses the background colour.

Size limits, measured on the written file:

| Output | Limit |
| --- | --- |
| Document JPEG | 200000 bytes |
| PDF | 1000000 bytes |
| Passport photo JPEG | 10000 bytes |

If a file cannot meet the limit without falling below the minimum quality, that item is an error and is not marked successful. A digitally signed PDF is copied unchanged. If that copy would exceed the PDF limit, it is not rewritten.

You can process a folder without the window:

```bat
run.bat --process C:\scans --output C:\scans\Processed
```

`--no-ocr` skips Tesseract. `--grayscale` writes the document pages in grayscale. The passport crop is still taken from the color image. `--grouping per_file` writes one PDF per source file instead of one PDF per document type.

## Windows setup

Someone else can download the folder. They do not need Git. They do not need Tesseract. Those are optional.

The download is the program's source, not a finished app. `setup.bat` is still required once on each computer. It installs the window and image libraries into a `.venv` folder inside the project. That folder is not on GitHub, so it cannot come along with the download. Their scans and your `Processed` folder stay on your PC.

1. Install [Python 3.10 or newer](https://www.python.org/downloads/windows/). Python 3.12 is preferred. On the installer, turn on **Add python.exe to PATH**. The Windows launcher entry `3.10-64` is enough.
2. Open https://github.com/thakuryash/DocFlowAuto. If the page asks them to sign in, add them under **Settings → Collaborators** first.
3. Click **Code**, then **Download ZIP**. Unzip it. The folder is named `DocFlowAuto-main`.
4. Open that folder and double-click `setup.bat`.

`setup.bat` installs the libraries and opens the window. After that, double-click `run.bat` in the same folder.

PowerShell does the same thing:

```powershell
cd $env:USERPROFILE\Downloads\DocFlowAuto-main
.\setup.bat
```

The next time:

```powershell
.\run.bat
```

From Git Bash, use a forward slash. A backslash in `.\setup_windows.ps1` is an escape, so Bash hands PowerShell the name `.setup_windows.ps1` and PowerShell reports that the file does not exist.

```bash
powershell.exe -NoProfile -ExecutionPolicy Bypass -File ./setup_windows.ps1
./run.bat
```

To get a newer copy later, download the ZIP again into a new folder and run `setup.bat` there. A folder cloned with Git can update in place:

```powershell
git clone https://github.com/thakuryash/DocFlowAuto.git
cd DocFlowAuto
.\setup.bat
```

```powershell
git pull
.\run.bat
```

Keyword reading is optional. Skip it unless you want the app to guess the document type from words on the page. The UB Mannheim Tesseract build, with English and Hindi, is the optional install:

https://github.com/UB-Mannheim/tesseract/wiki

The app looks on `PATH`, then in `C:\Program Files\Tesseract-OCR\tesseract.exe`. You can also set `TESSERACT_CMD` to the executable. Without Tesseract, pages are still cropped and exported, and you choose the document type yourself.

To build the exe, on Windows:

```bat
powershell.exe -NoProfile -ExecutionPolicy Bypass -File ./build_windows.ps1
```

That produces `dist\DocFlowAuto\DocFlowAuto.exe`. Tesseract is not inside the exe. The exe has to be built on Windows; this project does not ship a prebuilt one.

Optional settings live in `docflow_config.json` next to the working directory. Copy `docflow_config.example.json` and edit the byte limits or filename hints. Unknown keys are ignored. Manual crop rectangles are not read from that file.

## Tests

```bat
.venv\Scripts\python.exe -m pytest
```

The tests draw synthetic pages. Do not put real customer scans in the repository. `input/`, `output/`, `Processed/`, `samples/`, and image files are gitignored.

## How the code is split

The window is only a front end. `DocFLowAuto.pipeline`, `compress`, `export`, `classify`, and `photo` do not import Qt, so pytest can run them without a desktop session.

OpenCV is the headless package. The full `opencv-python` package also ships Qt and collides with PySide6. PySide6 Essentials is enough; the WebEngine modules are not used.

A page is oriented before the paper boundary is detected. A sideways register has horizontal rules only after it is turned, and those rules are what separate the page from the laptop or desk around it. Tesseract's orientation guess is used only above a confidence threshold, because a weak upside-down guess will flip a card that is already upright. Projection alone never applies a 180 degree flip.

The passport step looks for the printed photograph rectangle, usually in the upper right of a declaration, and checks that a face sits inside it. The saved image is that rectangle, not a generated face. Faces on an Aadhaar card or a bonafide certificate are ignored unless you draw a crop or tick the photograph option. The photograph is copied before any grayscale conversion, and it is never enlarged.

QR codes are detected as a pattern and are not decoded. An Aadhaar QR payload contains the identity number, and this app does not need that payload.

A signed PDF is recognized by `/ByteRange` together with `/Sig` and is byte-copied. Recompressing it would invalidate the signature. Password-protected PDFs are rejected rather than unlocked.

JPEG and PDF quality is a binary search on the encoded bytes. The image is scaled down only after the minimum quality is still too large, and only while the short side stays above the configured floor. The file is deleted if the size on disk does not match.

## Limits

- The app does not submit anything to a portal.
- Batch working images are limited to a long edge of 2200 pixels. That keeps a phone photo responsive; it also means a very small original cannot be made sharper.
- Photo edit keeps a working long edge up to 6000 pixels, and a PDF page up to 3000. Larger files are scaled for editing. The original file is not rewritten, and canvas zoom never changes the exported pixels.
- Photo and WordArt JPEG and PDF export keep the width and height you typed. They lower quality to meet the byte limit, and they refuse the save when even the minimum quality is still too big. The batch exporter can still scale a portal file down; that path is unchanged.
- Shadow correction is mild on purpose. It will not recover a blurred page, a missing corner, or a covered line.
- The paper detector expects one page that is brighter than the desk. A second sheet touching the page can leave a sliver. Drag the corners in that case.
- Upside-down pages are rotated only when orientation detection is confident. Use the rotate buttons otherwise.
- A portrait is exported automatically only when a face is found inside a photograph-shaped rectangle. If the detector misses, draw the rectangle.
- The face detector is the OpenCV frontal cascade. It misses some printed portraits, and a second face-like shape on the form is reported for review.
- Digitally signed detection is a byte scan for the signature markers, not a cryptographic verification.
- Tesseract is optional and is not bundled with the exe.
