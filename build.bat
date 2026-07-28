@echo off
setlocal enabledelayedexpansion

echo ===================================================
echo   Compilando Proyecto WireBrain (CMake + MinGW)
echo ===================================================

:: Crear carpeta build si no existe
if not exist build (
    echo Creando directorio build...
    mkdir build
)

:: Configurar el proyecto con CMake
echo.
echo [1/2] Configurando proyecto con CMake...
cmake -S . -B build -G "MinGW Makefiles"
if %errorlevel% neq 0 (
    echo.
    echo ERROR: Fallo la configuracion con CMake.
    exit /b %errorlevel%
)

:: Compilar el proyecto
echo.
echo [2/2] Compilando codigo...
cmake --build build
if %errorlevel% neq 0 (
    echo.
    echo ERROR: Fallo la compilacion del codigo.
    exit /b %errorlevel%
)

echo.
echo ===================================================
echo   PROCESO COMPLETADO SATISFACTORIAMENTE
echo   Binarios generados en la raiz del proyecto.
echo ===================================================
endlocal
