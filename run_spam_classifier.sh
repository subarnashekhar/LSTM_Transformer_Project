#!/usr/bin/env bash

# Stop the script if it encounters an error. This makes setup and debugging easier.
set -euo pipefail

# Get the absolute path of the folder that contains this shell script.
WORKDIR="$(cd "$(dirname "$0")" && pwd)"

# Tell the launcher which Python program it should run.
SCRIPT="$WORKDIR/spam_classifier.py"

# Store this project's dependencies in a separate virtual environment.
VENV_DIR="$WORKDIR/.venv-spam"
VENV_PY="$VENV_DIR/bin/python"

# Assume the computer is not an Intel Mac unless the following check confirms it.
IS_INTEL_MAC=false

# On macOS, uname reports both the operating system and the processor type.
if [[ "$(uname -s)" == "Darwin" && "$(uname -m)" == "x86_64" ]]; then
  IS_INTEL_MAC=true
fi

# Create the virtual environment only if it does not already exist.
if [[ ! -x "$VENV_PY" ]]; then
  if [[ "$IS_INTEL_MAC" == true ]]; then
    # TensorFlow 2.16.2 has a compatible Python 3.11 wheel for Intel Macs.
    if [[ -x "/usr/local/bin/python3.11" ]]; then
      BASE_PY="/usr/local/bin/python3.11"
    elif command -v python3.11 >/dev/null 2>&1; then
      BASE_PY="$(command -v python3.11)"
    else
      echo "Python 3.11 is required on Intel Macs for TensorFlow 2.16." >&2
      echo "Install Python 3.11 and then run this script again." >&2
      exit 1
    fi
  elif [[ -x "$WORKDIR/.venv/bin/python" ]]; then
    # Reuse the existing workspace environment on Apple Silicon if available.
    BASE_PY="$WORKDIR/.venv/bin/python"
  elif command -v python3 >/dev/null 2>&1; then
    # Otherwise, use Python 3 found in the system PATH.
    BASE_PY="$(command -v python3)"
  else
    echo "Python 3 was not found. Please install Python 3 and try again." >&2
    exit 1
  fi

  echo "Creating the project environment at $VENV_DIR..."
  "$BASE_PY" -m venv "$VENV_DIR"
fi

# Upgrade pip in the project environment before installing packages.
"$VENV_PY" -m pip install --upgrade pip >/dev/null 2>&1 || true

# Check whether the Python packages used by the script are already installed.
if ! "$VENV_PY" -c "import tensorflow, numpy, pandas, sklearn, matplotlib, requests" >/dev/null 2>&1; then
  echo "Installing the Python dependencies..."

  if [[ "$IS_INTEL_MAC" == true ]]; then
    # Install package versions known to work on Intel macOS.
    # NumPy 1.x avoids compatibility problems with TensorFlow 2.16.
    "$VENV_PY" -m pip install \
      "numpy<2" \
      "tensorflow==2.16.2" \
      pandas \
      scikit-learn \
      matplotlib \
      requests
  else
    # Apple Silicon and other systems can use current compatible versions.
    "$VENV_PY" -m pip install \
      "numpy<2" \
      tensorflow \
      pandas \
      scikit-learn \
      matplotlib \
      requests
  fi
fi

# Check that the Python file exists before trying to execute it.
if [[ ! -f "$SCRIPT" ]]; then
  echo "Could not find: $SCRIPT" >&2
  exit 1
fi

# Print a status message, then run the Python script inside the virtual environment.
echo "Running spam_classifier.py..."
exec "$VENV_PY" "$SCRIPT" "$@"
