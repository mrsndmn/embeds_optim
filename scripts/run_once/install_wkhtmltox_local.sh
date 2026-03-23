#!/usr/bin/env bash
# Installs wkhtmltox 0.12.6.1 to ~/.local/wkhtmltox (no root required).
# Adds the binaries to PATH in ~/.zshrc and ~/.bashrc if not already present.

set -euo pipefail

DEB_URL="https://github.com/wkhtmltopdf/packaging/releases/download/0.12.6.1-2/wkhtmltox_0.12.6.1-2.jammy_amd64.deb"
DEB_FILE="/tmp/wkhtmltox_0.12.6.1-2.jammy_amd64.deb"
INSTALL_DIR="$HOME/.local/wkhtmltox"
BIN_DIR="$INSTALL_DIR/usr/local/bin"
PATH_LINE='export PATH="$HOME/.local/wkhtmltox/usr/local/bin:$PATH"'

echo "Downloading wkhtmltox..."
wget -O "$DEB_FILE" "$DEB_URL"

echo "Extracting to $INSTALL_DIR..."
mkdir -p "$INSTALL_DIR"
dpkg-deb --extract "$DEB_FILE" "$INSTALL_DIR"

echo "Verifying installation..."
"$BIN_DIR/wkhtmltopdf" --version

for RC in "$HOME/.zshrc" "$HOME/.bashrc"; do
    if [ -f "$RC" ] && ! grep -qF 'wkhtmltox' "$RC"; then
        echo "" >> "$RC"
        echo "# wkhtmltox local install" >> "$RC"
        echo "$PATH_LINE" >> "$RC"
        echo "Added PATH entry to $RC"
    fi
done

echo "Done. Restart your shell or run: export PATH=\"$BIN_DIR:\$PATH\""
