; pack_win_nsis.nsi — 打包 Windows 原生完整安装包 YoungAi-<ver>-windows-x64-setup.exe
; 运行: makensis -DVER=0.6.0 -DOUTFILE=dist\YoungAi-v0.6.0-windows-x64-setup.exe client\packaging\pack_win_nsis.nsi
Unicode True
ManifestDPIAware true
SetCompressor /SOLID lzma

!include "MUI2.nsh"

!ifndef VER
  !define VER "0.6.0"
!endif
!ifndef OUTFILE
  !define OUTFILE "..\..\dist\YoungAi-v${VER}-windows-x64-setup.exe"
!endif

Name "YoungAi"
OutFile "${OUTFILE}"
InstallDir "$LOCALAPPDATA\YoungAi"
InstallDirRegKey HKCU "Software\Young" "InstallDir"
RequestExecutionLevel user

!define MUI_ICON "..\..\client\web\young.ico"
!define MUI_UNICON "..\..\client\web\young.ico"
!define MUI_ABORTWARNING
!define MUI_FINISHPAGE_RUN "$INSTDIR\young.exe"
!define MUI_FINISHPAGE_RUN_TEXT "立即启动 YoungAi"

!insertmacro MUI_PAGE_WELCOME
!insertmacro MUI_PAGE_DIRECTORY
!insertmacro MUI_PAGE_INSTFILES
!insertmacro MUI_PAGE_FINISH

!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES

!insertmacro MUI_LANGUAGE "SimpChinese"
!insertmacro MUI_LANGUAGE "English"

Section "YoungAi" SecMain
  nsExec::ExecToLog 'taskkill /F /IM young.exe /T'
  nsExec::ExecToLog 'taskkill /F /IM young-studio.exe /T'
  nsExec::ExecToLog 'taskkill /F /IM young-server.exe /T'
  nsExec::ExecToLog 'taskkill /F /IM ds4-train.exe /T'
  nsExec::ExecToLog 'taskkill /F /IM ds4-server.exe /T'
  Sleep 500
  SetOutPath "$INSTDIR"
  File "..\..\build\bin\young.exe"
  File "..\..\build\bin\young-studio.exe"
  File "..\..\build\bin\young-server.exe"
  File "..\..\build\bin\young-cli.exe"
  File "..\..\LICENSE"
  File "..\..\LICENSE-DeepSeek"

  SetOutPath "$INSTDIR\web"
  File "..\..\client\web\*.html"
  File "..\..\client\web\*.jpg"
  File "..\..\client\web\*.png"
  File "..\..\client\web\young.ico"
  File "..\..\client\web\manifest.webmanifest"
  File "..\..\client\web\sw.js"

  SetOutPath "$INSTDIR\skills"
  File /r "..\..\client\skills\*.*"

  SetOutPath "$INSTDIR\scripts"
  File "..\..\client\packaging\hf_install.ps1"
  File "..\..\client\packaging\hf_install.sh"
  File "..\..\client\packaging\qwen4_install.ps1"
  File "..\..\client\packaging\qwen4_install.sh"

  SetOutPath "$INSTDIR"
  WriteUninstaller "$INSTDIR\Uninstall.exe"

  CreateDirectory "$SMPROGRAMS\YoungAi"
  CreateShortcut "$SMPROGRAMS\YoungAi\YoungAi.lnk" "$INSTDIR\young.exe" "" "$INSTDIR\young.exe" 0
  CreateShortcut "$SMPROGRAMS\YoungAi\卸载 YoungAi.lnk" "$INSTDIR\Uninstall.exe"
  CreateShortcut "$DESKTOP\YoungAi.lnk" "$INSTDIR\young.exe" "" "$INSTDIR\young.exe" 0

  WriteRegStr HKCU "Software\Young" "InstallDir" "$INSTDIR"
  WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\Young" "DisplayName" "YoungAi"
  WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\Young" "DisplayIcon" "$INSTDIR\young.exe,0"
  WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\Young" "DisplayVersion" "${VER}"
  WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\Young" "Publisher" "YoungAi"
  WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\Young" "UninstallString" "$\"$INSTDIR\Uninstall.exe$\""
  WriteRegDWORD HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\Young" "NoModify" 1
  WriteRegDWORD HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\Young" "NoRepair" 1
SectionEnd

Section "Uninstall"
  nsExec::ExecToLog 'taskkill /F /IM young.exe /T'
  nsExec::ExecToLog 'taskkill /F /IM young-studio.exe /T'
  nsExec::ExecToLog 'taskkill /F /IM young-server.exe /T'
  nsExec::ExecToLog 'taskkill /F /IM ds4-train.exe /T'
  nsExec::ExecToLog 'taskkill /F /IM ds4-server.exe /T'
  Sleep 500
  Delete "$DESKTOP\YoungAi.lnk"
  Delete "$SMPROGRAMS\YoungAi\YoungAi.lnk"
  Delete "$SMPROGRAMS\YoungAi\卸载 YoungAi.lnk"
  RMDir "$SMPROGRAMS\YoungAi"

  Delete "$INSTDIR\young.exe"
  Delete "$INSTDIR\young-studio.exe"
  Delete "$INSTDIR\young-server.exe"
  Delete "$INSTDIR\young-cli.exe"
  Delete "$INSTDIR\ds4-train.exe"
  Delete "$INSTDIR\ds4-server.exe"
  Delete "$INSTDIR\ds4.exe"
  Delete "$INSTDIR\LICENSE"
  Delete "$INSTDIR\LICENSE-DeepSeek"
  Delete "$INSTDIR\Uninstall.exe"
  RMDir /r "$INSTDIR\web"
  RMDir /r "$INSTDIR\skills"
  RMDir /r "$INSTDIR\scripts"
  RMDir /r "$INSTDIR\gguf-tools"
  RMDir "$INSTDIR"

  DeleteRegKey HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\Young"
  DeleteRegKey HKCU "Software\Young"
SectionEnd
