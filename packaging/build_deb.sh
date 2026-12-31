#!/bin/sh
# Build dist/jdraw_<version>_all.deb. Usage: packaging/build_deb.sh [version]
set -eu

version="${1:-1.0.0}"
root="$(cd "$(dirname "$0")/.." && pwd)"
maintainer="${MAINTAINER:-$(git -C "$root" config user.name || id -un) <$(git -C "$root" config user.email || echo "$(id -un)@localhost")>}"
stage="$(mktemp -d)"
trap 'rm -rf "$stage"' EXIT
chmod 755 "$stage"
umask 022

for source in "$root"/*.py "$root/style.css"; do
    install -D -m 644 "$source" "$stage/usr/share/jdraw/$(basename "$source")"
done
install -D -m 755 "$root/packaging/jdraw" "$stage/usr/bin/jdraw"
install -D -m 644 "$root/packaging/org.jdraw.JDRaw.desktop" \
    "$stage/usr/share/applications/org.jdraw.JDRaw.desktop"
install -D -m 644 "$root/packaging/org.jdraw.JDRaw.svg" \
    "$stage/usr/share/icons/hicolor/scalable/apps/org.jdraw.JDRaw.svg"
install -D -m 644 "$root/LICENSE" "$stage/usr/share/doc/jdraw/copyright"
install -D -m 644 "$root/README.md" "$stage/usr/share/doc/jdraw/README.md"

mkdir "$stage/DEBIAN"
cat > "$stage/DEBIAN/control" <<EOF
Package: jdraw
Version: $version
Section: science
Priority: optional
Architecture: all
Maintainer: $maintainer
Installed-Size: $(du -sk "$stage/usr" | cut -f1)
Depends: python3 (>= 3.12), python3-gi, python3-gi-cairo, python3-cairo,
 python3-numpy, python3-rdkit, gir1.2-gtk-4.0 (>= 4.14), gir1.2-adw-1 (>= 1.5),
 adwaita-icon-theme, openbabel, default-jre-headless, libopsin-java,
 libautomaton-java, libcommons-cli-java, libcommons-io-java, liblog4j2-java,
 libwoodstox-java, libstax2-api-java
Description: JDRaw molecular structure sketcher
 Draw molecules, reaction schemes and orbital diagrams, clean up geometry in
 2D or 3D, and export images, SMILES, InChI and XYZ coordinates.
EOF

# Precompile for faster startup, and remove the caches again on uninstall.
cat > "$stage/DEBIAN/postinst" <<'EOF'
#!/bin/sh
set -e
python3 -m compileall -q /usr/share/jdraw >/dev/null || true
EOF
cat > "$stage/DEBIAN/prerm" <<'EOF'
#!/bin/sh
set -e
rm -rf /usr/share/jdraw/__pycache__
EOF
chmod 755 "$stage/DEBIAN/postinst" "$stage/DEBIAN/prerm"

mkdir -p "$root/dist"
dpkg-deb --root-owner-group --build "$stage" "$root/dist/jdraw_${version}_all.deb"
