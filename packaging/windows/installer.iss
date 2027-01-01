; Inno Setup script for the Cagentic installer. Built by build.py, which passes AppVersion.
;
; Per-user, no administrator prompt: it installs to %LOCALAPPDATA%\Programs like Ollama, VS Code
; and most modern desktop apps, so installing and updating never needs an admin. Uninstalling
; removes the app and asks whether to delete the user's data too (~\.config\cagentic: chats, notes, settings; default keep), the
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
; Held while files are being replaced, so a `cagentic` started meanwhile waits for the new
; version instead of loading half of each (updater.enter_cli_session).
SetupMutex=CagenticSetupRunning
; The installer puts {app} on the user's PATH for the terminal CLI; tell open Explorer windows
; so terminals started from now on see it.
ChangesEnvironment=yes

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked
Name: "autostart"; Description: "Start Cagentic in the background when I sign in"; GroupDescription: "Background:"
; cagentic.com, the terminal CLI, ships beside Cagentic.exe from the same build, so one update
; keeps both on one version. Windows tries .COM before .EXE, so `cagentic` in a terminal runs
; the CLI and never opens the window. Inno remembers deselected tasks, so an update from a
; version without this task gets its default (on), and one where it was unticked keeps it off.
Name: "addtopath"; Description: "Add the cagentic command to PATH, for terminals"; GroupDescription: "Terminal:"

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
Name: "{autodesktop}\Cagentic"; Filename: "{app}\Cagentic.exe"; AppUserModelID: "Cagentic.Desktop"; Tasks: desktopicon; Check: WantsDesktopIcon

[Registry]
; The same value the tray's "Start when I sign in" toggle writes (desktop_background.py), so
; the two stay one setting. --background starts the gateway with the window hidden in the tray.
Root: HKCU; Subkey: "Software\Microsoft\Windows\CurrentVersion\Run"; ValueType: string; ValueName: "Cagentic"; ValueData: """{app}\Cagentic.exe"" --background"; Tasks: autostart; Check: WantsAutostart

[Run]
Filename: "{app}\Cagentic.exe"; Description: "{cm:LaunchProgram,Cagentic}"; Flags: nowait postinstall skipifsilent
; An in-app update runs this installer silently with /RELAUNCH=1 (updater.py). Silent installs
; skip the line above, so this one reopens Cagentic where the old version closed.
Filename: "{app}\Cagentic.exe"; Flags: nowait runasoriginaluser; Check: ShouldRelaunch

[Code]
const
  RunKey = 'Software\Microsoft\Windows\CurrentVersion\Run';
  // Task Manager and Windows' Settings leave that entry where it is and note here that it is off.
  ApprovedKey = 'Software\Microsoft\Windows\CurrentVersion\Explorer\StartupApproved\Run';
  UninstallKey = 'Software\Microsoft\Windows\CurrentVersion\Uninstall\{6F3A2C1E-9B7D-4E58-A2C4-CA6E471C0A11}_is1';

var
  Installed, TicksAreCurrent: Boolean;

function ShouldRelaunch: Boolean;
begin
  Result := ExpandConstant('{param:RELAUNCH|0}') = '1';
end;

// Setup remembers what was ticked when Cagentic was first installed, and an in-app update uses
// that without showing it. "Start when I sign in", turned off in the app since, came back on
// with every update, and so did a desktop icon that had been deleted. So an update leaves both
// as it finds them.
function StartsAtSignIn: Boolean;
var
  Note: AnsiString;
begin
  Result := RegValueExists(HKEY_CURRENT_USER, RunKey, 'Cagentic');
  if RegQueryBinaryValue(HKEY_CURRENT_USER, ApprovedKey, 'Cagentic', Note) then
    if Length(Note) > 0 then
      if Ord(Note[1]) mod 2 = 1 then
        Result := False;
end;

function HasDesktopIcon: Boolean;
begin
  Result := FileExists(ExpandConstant('{autodesktop}\Cagentic.lnk'));
end;

function WantsAutostart: Boolean;
begin
  Result := (not ShouldRelaunch) or StartsAtSignIn;
end;

function WantsDesktopIcon: Boolean;
begin
  Result := (not ShouldRelaunch) or HasDesktopIcon;
end;

// The same for a newer installer run by hand: its ticks show how things are now.
procedure CurPageChanged(CurPageID: Integer);
begin
  if (CurPageID <> wpSelectTasks) or TicksAreCurrent or WizardSilent then
    exit;
  TicksAreCurrent := True;
  if not RegKeyExists(HKEY_CURRENT_USER, UninstallKey) then
    exit;
  if StartsAtSignIn then
    WizardSelectTasks('autostart')
  else
    WizardSelectTasks('!autostart');
  if HasDesktopIcon then
    WizardSelectTasks('desktopicon')
  else
    WizardSelectTasks('!desktopicon');
end;

// An in-app update starts this installer a moment before the app quits. Copying files while
// the old exe still holds them fails with "Error opening file for writing" (AnyGear hit exactly
// that), so wait up to 20 s for the mutex the app holds while it runs (desktop.py) to go away.
// The app has already waited for terminal sessions to close (updater.py), but one could open
// in the moment between, so give that up to a minute too: CloseApplications, the fallback,
// would end the session mid-conversation.
function InitializeSetup: Boolean;
var
  Waited: Integer;
begin
  Waited := 0;
  while ShouldRelaunch and (Waited < 60000) and
        ((CheckForMutexes('CagenticDesktopRunning') and (Waited < 20000)) or
         CheckForMutexes('CagenticCliRunning')) do
  begin
    Sleep(250);
    Waited := Waited + 250;
  end;
  Result := True;
end;

// ---- PATH, for the terminal CLI ----
// Written in code rather than [Registry] so an empty or missing user Path doesn't gain a stray
// leading ';', and so uninstall removes exactly our entry and nothing else.

const
  EnvKey = 'Environment';

function PathHasDir(Paths, Dir: string): Boolean;
begin
  Result := Pos(';' + Uppercase(Dir) + ';', ';' + Uppercase(Paths) + ';') > 0;
end;

procedure AddAppToPath;
var
  Paths, Dir: string;
begin
  Dir := ExpandConstant('{app}');
  if not RegQueryStringValue(HKEY_CURRENT_USER, EnvKey, 'Path', Paths) then
    Paths := '';
  if PathHasDir(Paths, Dir) then
    exit;
  if (Paths <> '') and (Copy(Paths, Length(Paths), 1) <> ';') then
    Paths := Paths + ';';
  RegWriteExpandStringValue(HKEY_CURRENT_USER, EnvKey, 'Path', Paths + Dir);
end;

procedure RemoveAppFromPath;
var
  Paths, Dir: string;
  P: Integer;
begin
  Dir := ExpandConstant('{app}');
  if not RegQueryStringValue(HKEY_CURRENT_USER, EnvKey, 'Path', Paths) then
    exit;
  Paths := ';' + Paths + ';';
  P := Pos(';' + Uppercase(Dir) + ';', Uppercase(Paths));
  if P = 0 then
    exit;
  Delete(Paths, P, Length(Dir) + 1);
  Paths := Copy(Paths, 2, Length(Paths) - 2);
  RegWriteExpandStringValue(HKEY_CURRENT_USER, EnvKey, 'Path', Paths);
end;

procedure CurStepChanged(CurStep: TSetupStep);
begin
  if CurStep = ssPostInstall then
  begin
    Installed := True;
    if WizardIsTaskSelected('addtopath') then
      AddAppToPath
    else
      RemoveAppFromPath;
    // A tick that was taken out changed nothing: Inno Setup only doesn't add it again. Nor did one
    // that was put in for what Windows' own switch had turned off.
    if TicksAreCurrent then
    begin
      RegDeleteValue(HKEY_CURRENT_USER, ApprovedKey, 'Cagentic');
      if not WizardIsTaskSelected('autostart') then
        RegDeleteValue(HKEY_CURRENT_USER, RunKey, 'Cagentic');
      if not WizardIsTaskSelected('desktopicon') then
        DeleteFile(ExpandConstant('{autodesktop}\Cagentic.lnk'));
    end;
  end;
end;

// Cagentic has quit for its update by now. One that failed ended without a word, and all there
// was to see was that Cagentic had gone. Run by hand, the same installer says what is wrong.
procedure DeinitializeSetup;
var
  Code: Integer;
begin
  if ShouldRelaunch and not Installed then
    if MsgBox('The update of Cagentic didn''t finish.' + #13#10#13#10 +
              'Do you want to open the installer and try again? Your chats and settings stay ' +
              'as they are.', mbError, MB_YESNO) = IDYES then
      ShellExec('', ExpandConstant('{srcexe}'), '', '', SW_SHOWNORMAL, ewNoWait, Code);
end;

// Closing the window leaves Cagentic running beside the clock, so it nearly always runs when it
// is uninstalled. The files in use stayed behind then, and so did an app without the rest of
// them. It is asked to quit (desktop.py, QUIT_FLAG); a terminal session only its owner can end.
function InitializeUninstall: Boolean;
var
  Code: Integer;
begin
  if CheckForMutexes('CagenticDesktopRunning') then
  begin
    Exec(ExpandConstant('{app}\Cagentic.exe'), '--quit', '', SW_SHOWNORMAL,
         ewWaitUntilTerminated, Code);
    Sleep(500);
  end;
  Result := True;
  while Result and CheckForMutexes('CagenticDesktopRunning,CagenticCliRunning') do
    Result := SuppressibleMsgBox('Cagentic is still running.' + #13#10#13#10 +
                                 'Quit it with a right click on its icon beside the clock, and ' +
                                 'close it in your terminal. Then choose OK.',
                                 mbError, MB_OKCANCEL, IDCANCEL) = IDOK;
end;

// The tray toggle can turn sign-in start on after install, where Inno never saw it, so the
// uninstaller removes the value itself rather than relying on the [Registry] flag.
procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
begin
  if CurUninstallStep = usUninstall then
  begin
    RegDeleteValue(HKEY_CURRENT_USER, RunKey, 'Cagentic');
    RegDeleteValue(HKEY_CURRENT_USER, ApprovedKey, 'Cagentic');
    RemoveAppFromPath;
  end;
  // What voice chat downloaded, 830 MB, is nobody's data.
  if CurUninstallStep = usPostUninstall then
    DelTree(ExpandConstant('{%USERPROFILE}') + '\.config\cagentic\voice', True, True, True);
  // Chats, memories and settings live in %USERPROFILE%\.config\cagentic, outside {app},
  // so uninstalling used to leave all of it behind without saying so (Dec 2026 checklist
  // audit, gap 8). Ask, defaulting to keep: a reinstall should find everything where it was.
  // Never in a silent uninstall, which nobody is watching.
  if (CurUninstallStep = usPostUninstall) and (not UninstallSilent) then
  begin
    if MsgBox('Also delete your Cagentic data on this computer?' + #13#10#13#10 +
              'Chats, memories, notes, settings and API keys in ' +
              ExpandConstant('{%USERPROFILE}') + '\.config\cagentic will be removed. ' +
              'Choose No to keep them for a later reinstall.',
              mbConfirmation, MB_YESNO or MB_DEFBUTTON2) = IDYES then
      DelTree(ExpandConstant('{%USERPROFILE}') + '\.config\cagentic', True, True, True);
  end;
end;
