#!/bin/bash

echo "🚀 Memulai instalasi paket dari requirements.txt..."

while read requirement; do
  if [[ -z "$requirement" || "$requirement" == \#* ]]; then
    continue
  fi

  echo "📦 Menginstal: $requirement"
  pip3 install "$requirement" --break-system-packages

  if [[ $? -ne 0 ]]; then
    echo "❌ Gagal: $requirement"
  else
    echo "✅ Berhasil: $requirement"
  fi
done < requirements.txt

echo "🎉 Instalasi selesai (dengan atau tanpa kegagalan)."
