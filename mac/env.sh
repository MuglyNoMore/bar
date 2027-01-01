# For the other scripts: where setup-deps.sh put the libraries.
deps=${BARFOO_DEPS:-/opt/barfoo-deps}
env=$deps/env
export MACOSX_DEPLOYMENT_TARGET=11.0
export PKG_CONFIG=$env/bin/pkg-config PKG_CONFIG_PATH=$env/lib/pkgconfig:$env/share/pkgconfig
export RUSTFLAGS="--remap-path-prefix=$HOME=~ --remap-path-prefix=$PWD=barfoo -L native=$env/lib -C link-arg=-Wl,-headerpad_max_install_names -C link-arg=-Wl,-rpath,$env/lib"
