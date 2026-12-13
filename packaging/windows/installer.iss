; Inno Setup script for the Cagentic installer. Built by build.py, which passes AppVersion.
;
; Per-user, no administrator prompt: it installs to %LOCALAPPDATA%\Programs like Ollama, VS Code
; and most modern desktop apps, so installing and updating never needs an admin. Uninstalling
; removes the app and leaves the user's data (~\.config\cagentic: chats, notes, settings), the
; same as uninstalling a browser keeps its profile.

#ifndef AppVersion
  #define AppVersion "0.0.0"
#endif
#define Root "..\.."

[Setup]
AppId={{6F3A2C1E-9B7D-4E58-A2C4-CA6E471C0A11}
AppName=Cagentic
AppVersion={#AppVersion}
AppVerName=Cagentic {#AppVersion}
AppPublisher=Cagentic
AppPublisherURL=https://github.com/Darthness2/Cagentic
AppSupportURL=https://github.com/Darthness2/Cagentic/issues
DefaultDirName={localappdata}\Programs\Cagentic
DefaultGroupName=Cagentic
DisableProgramGroupPage=yes
DisableDirPage=auto
PrivilegesRequired=lowest
OutputDir={#Root}\dist
OutputBaseFilename=Cagentic-Setup-{#AppVersion}
SetupIconFile={#Root}\cagentic\desktop_assets\cagentic.ico
UninstallDisplayIcon={app}\Cagentic.exe
UninstallDisplayName=Cagentic
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0.17763
; A running copy holds its files open; ask it to close rather than failing halfway.
CloseApplications=yes

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Files]
Source: "{#Root}\dist\Cagentic\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[InstallDelete]
; An update replaces the whole runtime: a module left over from the previous version would be
; imported in preference to nothing and break in ways nobody could reproduce.
Type: filesandordirs; Name: "{app}\_internal"

[Icons]
; Same AppUserModelID the app sets on itself, so a pinned taskbar icon and the running window
; are one entry rather than two.
Name: "{autoprograms}\Cagentic"; Filename: "{app}\Cagentic.exe"; AppUserModelID: "Cagentic.Desktop"
Name: "{autodesktop}\Cagentic"; Filename: "{app}\Cagentic.exe"; AppUserModelID: "Cagentic.Desktop"; Tasks: desktopicon

[Run]
Filename: "{app}\Cagentic.exe"; Description: "{cm:LaunchProgram,Cagentic}"; Flags: nowait postinstall skipifsilent
