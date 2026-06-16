# Tugas Metode Numerik Bab 11

## Identitas

Nama : Mohammad Zarhan Ali

NIM : F5512520087

Mata Kuliah : Metode Numerik

Buku Referensi : Numerical Methods for Engineers - Steven C. Chapra & Raymond P. Canale (6th Edition)

---

## Deskripsi

Repositori ini berisi penyelesaian soal 11.1 sampai 11.28 pada Chapter 11 **Special Matrices and Gauss-Seidel**.

Soal yang bersifat komputasi diselesaikan menggunakan Python dan disimpan dalam file `.py` secara terpisah. Beberapa soal yang membutuhkan penjelasan tambahan, analisis, dan verifikasi hasil dituliskan pada README ini.

Penyelesaian dilakukan dengan memprioritaskan implementasi algoritma metode numerik dibandingkan penggunaan fungsi penyelesai instan dari library Python.

---

## Struktur Repository

```text
Metode_Numerik/

README.md

11_01.py
11_02.py
11_03.py
11_04.py
11_05.py
11_06.py
11_07.py
11_08.py
11_09.py
11_10.py
11_11.py
11_12.py
11_13.py
11_14.py
11_15.py
11_16.py
11_17.py
11_18.py
11_19.py
11_20.py
11_21.py
11_22.py
11_23.py
11_24.py
11_25.py
11_26.py
11_27.py
11_28.py
```

---

## Metode yang Digunakan

Beberapa metode numerik yang digunakan pada tugas ini antara lain:

- Thomas Algorithm
- LU Decomposition
- Cholesky Decomposition
- Jacobi Iteration
- Gauss-Seidel Iteration
- Successive Over Relaxation (SOR)
- Operasi Matriks Khusus

---

# Pembahasan dan Analisis Soal

## Soal 11.2 - Menentukan Invers Matriks Menggunakan Dekomposisi LU

### Tujuan

Menentukan invers matriks menggunakan hasil dekomposisi LU.

### Penjelasan

Dekomposisi LU memecah matriks A menjadi dua matriks, yaitu matriks segitiga bawah (L) dan matriks segitiga atas (U).

Secara matematis:

A = L × U

Untuk memperoleh invers matriks, setiap kolom matriks identitas diselesaikan menggunakan substitusi maju (forward substitution) dan substitusi mundur (back substitution).

Setelah seluruh kolom selesai dihitung, hasilnya digabungkan menjadi matriks invers A⁻¹.

### Verifikasi

Keakuratan hasil diperiksa dengan mengalikan:

A × A⁻¹

Jika hasilnya berupa matriks identitas, maka invers yang diperoleh sudah benar.

### Kesimpulan

Dekomposisi LU dapat digunakan untuk menentukan invers matriks secara efisien, terutama ketika matriks yang sama digunakan untuk beberapa perhitungan.

---

## Soal 11.4 - Verifikasi Dekomposisi Cholesky

### Tujuan

Memverifikasi hasil dekomposisi Cholesky pada Example 11.2.

### Penjelasan

Dekomposisi Cholesky memecah matriks simetris positif definit menjadi matriks segitiga bawah dan transposenya.

Secara matematis:

A = L × Lᵀ

Verifikasi dilakukan dengan mengalikan kembali matriks L dan Lᵀ.

Jika hasilnya sama dengan matriks awal, maka dekomposisi yang diperoleh sudah benar.

### Kesimpulan

Dekomposisi Cholesky dinyatakan valid apabila proses rekonstruksi menghasilkan kembali matriks semula.

---

## Soal 11.14 - Perbandingan Metode Jacobi dan Gauss-Seidel

### Penjelasan

Metode Jacobi menggunakan seluruh nilai dari iterasi sebelumnya untuk menghitung solusi baru.

Metode Gauss-Seidel menggunakan nilai yang baru diperoleh pada iterasi yang sedang berlangsung.

Karena memanfaatkan informasi terbaru, Gauss-Seidel umumnya memerlukan jumlah iterasi yang lebih sedikit.

### Kesimpulan

Gauss-Seidel cenderung lebih efisien dibandingkan Jacobi pada banyak kasus sistem persamaan linear.

---

## Soal 11.15 - Analisis Konvergensi Metode Iteratif

### Penjelasan

Konvergensi metode iteratif dipengaruhi oleh karakteristik matriks koefisien.

Metode Jacobi dan Gauss-Seidel akan lebih mudah konvergen apabila matriks memiliki sifat dominasi diagonal (diagonally dominant), yaitu nilai absolut elemen diagonal utama lebih besar dibandingkan jumlah nilai absolut elemen lain pada baris yang sama.

Secara matematis:

|aᵢᵢ| > Σ|aᵢⱼ|, untuk i ≠ j

Jika kondisi tersebut tidak terpenuhi, iterasi dapat berjalan lambat atau bahkan divergen.

### Kesimpulan

Dominasi diagonal merupakan faktor penting yang menentukan keberhasilan metode iteratif.

---

## Kesimpulan Umum

Melalui pengerjaan soal 11.1–11.28, diperoleh pemahaman mengenai penggunaan matriks khusus dan metode iteratif dalam menyelesaikan sistem persamaan linear.

Implementasi Python membantu mempercepat proses komputasi, memudahkan verifikasi hasil, serta memberikan gambaran mengenai efisiensi setiap metode numerik yang digunakan.