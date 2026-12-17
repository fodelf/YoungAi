; pack_win_nsis.nsi — 打包 Windows 原生安装向导 Young-<ver>-windows-x64-setup.exe
; 运行: makensis -DVER=0.6.0 -DOUTFILE=dist\Young-v0.6.0-windows-x64-setup.exe gguf-tools\scripts\pack_win_nsis.nsi
Unicode True
ManifestDPIAware true

!include "MUI2.nsh"

!ifndef VER
  !define VER "0.6.0"
!endif
!ifndef OUTFILE
  !define OUTFILE "..\..\dist\Young-v${VER}-windows-x64-setup.exe"
!endif

Name "YoungAi"
OutFile "${OUTFILE}"
InstallDir "$LOCALAPPDATA\Young"
InstallDirRegKey HKCU "Software\Young" "InstallDir"
RequestExecutionLevel user

!define MUI_ICON "..\..\web\young.ico"
!define MUI_UNICON "..\..\web\young.ico"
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

Section "Young" SecMain
  SetOutPath "$INSTDIR"
  File "..\..\young.exe"
  File "..\..\LICENSE"
  File "..\..\LICENSE-DeepSeek"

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
  Delete "$DESKTOP\YoungAi.lnk"
  Delete "$SMPROGRAMS\YoungAi\YoungAi.lnk"
  Delete "$SMPROGRAMS\YoungAi\卸载 YoungAi.lnk"
  RMDir "$SMPROGRAMS\YoungAi"

  Delete "$INSTDIR\young.exe"
  Delete "$INSTDIR\LICENSE"
  Delete "$INSTDIR\LICENSE-DeepSeek"
  Delete "$INSTDIR\Uninstall.exe"
  RMDir "$INSTDIR"

  DeleteRegKey HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\Young"
  DeleteRegKey HKCU "Software\Young"
SectionEnd
