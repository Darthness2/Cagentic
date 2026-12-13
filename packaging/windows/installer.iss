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
Name: "autostart"; Description: "Start Cagentic in the background when I sign in"; GroupDescription: "Background:"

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

[Registry]
; The same value the tray's "Start when I sign in" toggle writes (desktop_background.py), so
; the two stay one setting. --background starts the gateway with the window hidden in the tray.
Root: HKCU; Subkey: "Software\Microsoft\Windows\CurrentVersion\Run"; ValueType: string; ValueName: "Cagentic"; ValueData: """{app}\Cagentic.exe"" --background"; Tasks: autostart

[Run]
Filename: "{app}\Cagentic.exe"; Description: "{cm:LaunchProgram,Cagentic}"; Flags: nowait postinstall skipifsilent
; An in-app update runs this installer silently with /RELAUNCH=1 (updater.py). Silent installs
; skip the line above, so this one reopens Cagentic where the old version closed.
Filename: "{app}\Cagentic.exe"; Flags: nowait runasoriginaluser; Check: ShouldRelaunch

[Code]
function ShouldRelaunch: Boolean;
begin
  Result := ExpandConstant('{param:RELAUNCH|0}') = '1';
end;

// An in-app update starts this installer a moment before the app quits. Copying files while
// the old exe still holds them fails with "Error opening file for writing" (AnyGear hit exactly
// that), so wait up to 15 s for the mutex the app holds while it runs (desktop.py) to go away.
// CloseApplications stays as the fallback if it never does.
function InitializeSetup: Boolean;
var
  Waited: Integer;
begin
  Waited := 0;
  while ShouldRelaunch and CheckForMutexes('CagenticDesktopRunning') and (Waited < 15000) do
  begin
    Sleep(250);
    Waited := Waited + 250;
  end;
  Result := True;
end;

// The tray toggle can turn sign-in start on after install, where Inno never saw it, so the
// uninstaller removes the value itself rather than relying on the [Registry] flag.
procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
begin
  if CurUninstallStep = usUninstall then
    RegDeleteValue(HKEY_CURRENT_USER, 'Software\Microsoft\Windows\CurrentVersion\Run', 'Cagentic');
end;
