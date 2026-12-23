; TensorLang installer (Inno Setup .iss)
; Requiere Inno Setup (iscc.exe). Compilar desde una terminal:
;   iscc.exe tensorlang.iss
; O en el Explorer: abrir tensorlang.iss y elegir "Compile".
;
; Rutas fuente (ajustá a tu máquina):
;   CLI:  %USERPROFILE%\.cargo\bin\tensorlang.exe
;   GUI:  E:\tensorlang\gui\tensorlang-gui.exe
; La instalación la pone el usuario en el directorio de instalación
; (por defecto {pf}\TensorLang).

[Setup]
AppName=TensorLang
AppVersion=1.5.13
AppPublisher=TensorLang
DefaultDirName={pf}\TensorLang
DefaultGroupName=TensorLang
OutputDir=.
OutputBaseFilename=TensorLang
Compression=lzma
SolidCompression=yes
WizardStyle=modern

[Files]
Source: "C:\Users\alexander\.cargo\bin\tensorlang.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "E:\tensorlang\gui\tensorlang-gui.exe"; DestDir: "{app}"; Flags: ignoreversion
; Helpers de spawn de GLib: GSubprocess en Windows lanza al CLI a traves
; de gspawn-win64-helper(.exe/-console.exe), que busca junto a libglib o
; en el PATH. Sin ellos, en una maquina sin MSYS2, Ejecutar falla con
; "Failed to execute helper program (No such file or directory)".
Source: "E:\msys64-gtk\ucrt64\bin\gspawn-win64-helper.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "E:\msys64-gtk\ucrt64\bin\gspawn-win64-helper-console.exe"; DestDir: "{app}"; Flags: ignoreversion
; Runtime GTK: cierre transitivo de DLLs de MSYS2 UCRT64 (medido con objdump)
Source: "E:\msys64-gtk\ucrt64\bin\libLerc.dll"; DestDir: "{app}"; Flags: ignoreversion
Source: "E:\msys64-gtk\ucrt64\bin\libbrotlicommon.dll"; DestDir: "{app}"; Flags: ignoreversion
Source: "E:\msys64-gtk\ucrt64\bin\libbrotlidec.dll"; DestDir: "{app}"; Flags: ignoreversion
Source: "E:\msys64-gtk\ucrt64\bin\libbz2-1.dll"; DestDir: "{app}"; Flags: ignoreversion
Source: "E:\msys64-gtk\ucrt64\bin\libcairo-2.dll"; DestDir: "{app}"; Flags: ignoreversion
Source: "E:\msys64-gtk\ucrt64\bin\libcairo-gobject-2.dll"; DestDir: "{app}"; Flags: ignoreversion
Source: "E:\msys64-gtk\ucrt64\bin\libcairo-script-interpreter-2.dll"; DestDir: "{app}"; Flags: ignoreversion
Source: "E:\msys64-gtk\ucrt64\bin\libdatrie-1.dll"; DestDir: "{app}"; Flags: ignoreversion
Source: "E:\msys64-gtk\ucrt64\bin\libdeflate.dll"; DestDir: "{app}"; Flags: ignoreversion
Source: "E:\msys64-gtk\ucrt64\bin\libepoxy-0.dll"; DestDir: "{app}"; Flags: ignoreversion
Source: "E:\msys64-gtk\ucrt64\bin\libexpat-1.dll"; DestDir: "{app}"; Flags: ignoreversion
Source: "E:\msys64-gtk\ucrt64\bin\libffi-8.dll"; DestDir: "{app}"; Flags: ignoreversion
Source: "E:\msys64-gtk\ucrt64\bin\libfontconfig-1.dll"; DestDir: "{app}"; Flags: ignoreversion
Source: "E:\msys64-gtk\ucrt64\bin\libfreetype-6.dll"; DestDir: "{app}"; Flags: ignoreversion
Source: "E:\msys64-gtk\ucrt64\bin\libfribidi-0.dll"; DestDir: "{app}"; Flags: ignoreversion
Source: "E:\msys64-gtk\ucrt64\bin\libgcc_s_seh-1.dll"; DestDir: "{app}"; Flags: ignoreversion
Source: "E:\msys64-gtk\ucrt64\bin\libgdk_pixbuf-2.0-0.dll"; DestDir: "{app}"; Flags: ignoreversion
Source: "E:\msys64-gtk\ucrt64\bin\libgio-2.0-0.dll"; DestDir: "{app}"; Flags: ignoreversion
Source: "E:\msys64-gtk\ucrt64\bin\libglib-2.0-0.dll"; DestDir: "{app}"; Flags: ignoreversion
Source: "E:\msys64-gtk\ucrt64\bin\libgmodule-2.0-0.dll"; DestDir: "{app}"; Flags: ignoreversion
Source: "E:\msys64-gtk\ucrt64\bin\libgobject-2.0-0.dll"; DestDir: "{app}"; Flags: ignoreversion
Source: "E:\msys64-gtk\ucrt64\bin\libgraphene-1.0-0.dll"; DestDir: "{app}"; Flags: ignoreversion
Source: "E:\msys64-gtk\ucrt64\bin\libgraphite2.dll"; DestDir: "{app}"; Flags: ignoreversion
Source: "E:\msys64-gtk\ucrt64\bin\libgstallocators-1.0-0.dll"; DestDir: "{app}"; Flags: ignoreversion
Source: "E:\msys64-gtk\ucrt64\bin\libgstaudio-1.0-0.dll"; DestDir: "{app}"; Flags: ignoreversion
Source: "E:\msys64-gtk\ucrt64\bin\libgstbase-1.0-0.dll"; DestDir: "{app}"; Flags: ignoreversion
Source: "E:\msys64-gtk\ucrt64\bin\libgstd3d12-1.0-0.dll"; DestDir: "{app}"; Flags: ignoreversion
Source: "E:\msys64-gtk\ucrt64\bin\libgstd3dshader-1.0-0.dll"; DestDir: "{app}"; Flags: ignoreversion
Source: "E:\msys64-gtk\ucrt64\bin\libgstgl-1.0-0.dll"; DestDir: "{app}"; Flags: ignoreversion
Source: "E:\msys64-gtk\ucrt64\bin\libgstpbutils-1.0-0.dll"; DestDir: "{app}"; Flags: ignoreversion
Source: "E:\msys64-gtk\ucrt64\bin\libgstplay-1.0-0.dll"; DestDir: "{app}"; Flags: ignoreversion
Source: "E:\msys64-gtk\ucrt64\bin\libgstreamer-1.0-0.dll"; DestDir: "{app}"; Flags: ignoreversion
Source: "E:\msys64-gtk\ucrt64\bin\libgsttag-1.0-0.dll"; DestDir: "{app}"; Flags: ignoreversion
Source: "E:\msys64-gtk\ucrt64\bin\libgstvideo-1.0-0.dll"; DestDir: "{app}"; Flags: ignoreversion
Source: "E:\msys64-gtk\ucrt64\bin\libgtk-4-1.dll"; DestDir: "{app}"; Flags: ignoreversion
Source: "E:\msys64-gtk\ucrt64\bin\libharfbuzz-0.dll"; DestDir: "{app}"; Flags: ignoreversion
Source: "E:\msys64-gtk\ucrt64\bin\libharfbuzz-subset-0.dll"; DestDir: "{app}"; Flags: ignoreversion
Source: "E:\msys64-gtk\ucrt64\bin\libiconv-2.dll"; DestDir: "{app}"; Flags: ignoreversion
Source: "E:\msys64-gtk\ucrt64\bin\libintl-8.dll"; DestDir: "{app}"; Flags: ignoreversion
Source: "E:\msys64-gtk\ucrt64\bin\libjbig-0.dll"; DestDir: "{app}"; Flags: ignoreversion
Source: "E:\msys64-gtk\ucrt64\bin\libjpeg-8.dll"; DestDir: "{app}"; Flags: ignoreversion
Source: "E:\msys64-gtk\ucrt64\bin\liblzma-5.dll"; DestDir: "{app}"; Flags: ignoreversion
Source: "E:\msys64-gtk\ucrt64\bin\liblzo2-2.dll"; DestDir: "{app}"; Flags: ignoreversion
Source: "E:\msys64-gtk\ucrt64\bin\liborc-0.4-0.dll"; DestDir: "{app}"; Flags: ignoreversion
Source: "E:\msys64-gtk\ucrt64\bin\libpango-1.0-0.dll"; DestDir: "{app}"; Flags: ignoreversion
Source: "E:\msys64-gtk\ucrt64\bin\libpangocairo-1.0-0.dll"; DestDir: "{app}"; Flags: ignoreversion
Source: "E:\msys64-gtk\ucrt64\bin\libpangoft2-1.0-0.dll"; DestDir: "{app}"; Flags: ignoreversion
Source: "E:\msys64-gtk\ucrt64\bin\libpangowin32-1.0-0.dll"; DestDir: "{app}"; Flags: ignoreversion
Source: "E:\msys64-gtk\ucrt64\bin\libpcre2-8-0.dll"; DestDir: "{app}"; Flags: ignoreversion
Source: "E:\msys64-gtk\ucrt64\bin\libpixman-1-0.dll"; DestDir: "{app}"; Flags: ignoreversion
Source: "E:\msys64-gtk\ucrt64\bin\libpng16-16.dll"; DestDir: "{app}"; Flags: ignoreversion
Source: "E:\msys64-gtk\ucrt64\bin\libsharpyuv-0.dll"; DestDir: "{app}"; Flags: ignoreversion
Source: "E:\msys64-gtk\ucrt64\bin\libstdc++-6.dll"; DestDir: "{app}"; Flags: ignoreversion
Source: "E:\msys64-gtk\ucrt64\bin\libthai-0.dll"; DestDir: "{app}"; Flags: ignoreversion
Source: "E:\msys64-gtk\ucrt64\bin\libtiff-6.dll"; DestDir: "{app}"; Flags: ignoreversion
Source: "E:\msys64-gtk\ucrt64\bin\libwebp-7.dll"; DestDir: "{app}"; Flags: ignoreversion
Source: "E:\msys64-gtk\ucrt64\bin\libwinpthread-1.dll"; DestDir: "{app}"; Flags: ignoreversion
Source: "E:\msys64-gtk\ucrt64\bin\libz-1.dll"; DestDir: "{app}"; Flags: ignoreversion
Source: "E:\msys64-gtk\ucrt64\bin\libzstd.dll"; DestDir: "{app}"; Flags: ignoreversion
Source: "E:\msys64-gtk\ucrt64\bin\vulkan-1.dll"; DestDir: "{app}"; Flags: ignoreversion
Source: "E:\msys64-gtk\ucrt64\bin\zlib1.dll"; DestDir: "{app}"; Flags: ignoreversion
Source: "E:\msys64-gtk\ucrt64\lib\gdk-pixbuf-2.0\2.10.0\loaders\*.dll"; DestDir: "{app}\lib\gdk-pixbuf-2.0\2.10.0\loaders"; Flags: ignoreversion
Source: "E:\msys64-gtk\ucrt64\share\icons\Adwaita\*"; DestDir: "{app}\share\icons\Adwaita"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "E:\msys64-gtk\ucrt64\share\icons\hicolor\*"; DestDir: "{app}\share\icons\hicolor"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\TensorLang"; Filename: "{app}\tensorlang.exe"; Flags: ignorereadkey
Name: "{group}\TensorLang GUI"; Filename: "{app}\tensorlang-gui.exe"; Flags: ignorereadkey
