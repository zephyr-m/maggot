# Окружение живого режима на NixOS (ZEP-144): `nix-shell` в корне, потом python -m runs.live …
# Колёса pip (MuJoCo, Rerun, sounddevice, CTranslate2) ищут системные библиотеки через nix-ld:
# здесь — окна, звук и GL, карта NVIDIA (драйвер и cuBLAS/cuDNN группы gpu); espeak-ng — голос мамы
# в зонде голоса УЗИ живого (веха 2.8, worlds/room3d/voice.py).
{ pkgs ? import <nixpkgs> { } }:
let
  libs = with pkgs; [
    wayland
    libxkbcommon
    vulkan-loader
    libGL
    portaudio
    xorg.libX11
    xorg.libXcursor
    xorg.libXrandr
    xorg.libXi
    xorg.libXinerama
    xorg.libXext
    libdecor
  ];
  libPath = pkgs.lib.makeLibraryPath libs;
in
pkgs.mkShell {
  packages = [ pkgs.espeak-ng ];
  shellHook = ''
    export LD_LIBRARY_PATH="$NIX_LD_LIBRARY_PATH:${libPath}"
    for dir in "$PWD"/.venv/lib/*/site-packages/nvidia/*/lib; do
      if [ -d "$dir" ]; then
        LD_LIBRARY_PATH="$LD_LIBRARY_PATH:$dir"
      fi
    done
    export LD_LIBRARY_PATH="$LD_LIBRARY_PATH:/run/opengl-driver/lib"
    if [ -f .venv/bin/activate ]; then
      source .venv/bin/activate
    fi
  '';
}
