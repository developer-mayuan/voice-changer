//! 単一生産者・単一消費者のロックフリー f32 リングバッファ。
//! 音声コールバックから確保もロックもなしで使う。
use std::{
    cell::UnsafeCell,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

/// 音声を 0 で上書きする。volatile なので、すぐあとで解放するメモリへの書き込みも省かれない。
pub fn overwrite(samples: &mut [f32]) {
    for v in samples {
        // SAFETY: 有効な参照への書き込み。
        unsafe { std::ptr::write_volatile(v, 0.0) };
    }
}

/// 確保してある分をすべて 0 で上書きして、空にする。
pub fn overwrite_all(buffer: &mut Vec<f32>) {
    buffer.resize(buffer.capacity(), 0.0);
    overwrite(buffer);
    buffer.clear();
}

/// 音声の作業バッファ。捨てるときに 0 で上書きする。
pub struct Scratch(Vec<f32>);
impl Scratch {
    pub fn new(len: usize) -> Self {
        Self(vec![0.0; len])
    }
}
impl std::ops::Deref for Scratch {
    type Target = [f32];
    fn deref(&self) -> &[f32] {
        &self.0
    }
}
impl std::ops::DerefMut for Scratch {
    fn deref_mut(&mut self) -> &mut [f32] {
        &mut self.0
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        overwrite_all(&mut self.0);
    }
}

struct Shared {
    buf: Box<[UnsafeCell<f32>]>,
    mask: usize,
    /// 書き込み済みの総数 (wrapping)。生産者だけが更新する。
    write: AtomicUsize,
    /// 読み出し済みの総数 (wrapping)。消費者だけが更新する。
    read: AtomicUsize,
}
// SAFETY: 生産者は [write, read + cap) の区間、消費者は [read, write) の区間だけに触れる。
unsafe impl Sync for Shared {}
unsafe impl Send for Shared {}
/// 再生し終わった音もバッファには残っているので、両側が手放したときに全体を上書きする。
impl Drop for Shared {
    fn drop(&mut self) {
        for v in &mut self.buf {
            overwrite(std::slice::from_mut(v.get_mut()));
        }
    }
}

pub struct Producer(Arc<Shared>);
pub struct Consumer(Arc<Shared>);

/// 容量は 2 のべき乗に切り上げる。
pub fn ring(capacity: usize) -> (Producer, Consumer) {
    let cap = capacity.max(2).next_power_of_two();
    let shared = Arc::new(Shared {
        buf: (0..cap).map(|_| UnsafeCell::new(0.0)).collect(),
        mask: cap - 1,
        write: AtomicUsize::new(0),
        read: AtomicUsize::new(0),
    });
    (Producer(shared.clone()), Consumer(shared))
}

impl Producer {
    pub fn len(&self) -> usize {
        let s = &self.0;
        s.write
            .load(Ordering::Relaxed)
            .wrapping_sub(s.read.load(Ordering::Acquire))
    }
    pub fn free(&self) -> usize {
        self.0.buf.len() - self.len()
    }
    /// 入るだけ書き込み、書き込んだ数を返す。
    pub fn push(&mut self, data: &[f32]) -> usize {
        let s = &self.0;
        let write = s.write.load(Ordering::Relaxed);
        let n = data.len().min(self.free());
        for (i, &value) in data[..n].iter().enumerate() {
            // SAFETY: 上の区間の不変条件。
            unsafe { *s.buf[write.wrapping_add(i) & s.mask].get() = value };
        }
        s.write.store(write.wrapping_add(n), Ordering::Release);
        n
    }
}

impl Consumer {
    pub fn len(&self) -> usize {
        let s = &self.0;
        s.write
            .load(Ordering::Acquire)
            .wrapping_sub(s.read.load(Ordering::Relaxed))
    }
    /// あるだけ読み出し、読み出した数を返す。
    pub fn pop(&mut self, out: &mut [f32]) -> usize {
        let s = &self.0;
        let read = s.read.load(Ordering::Relaxed);
        let n = out.len().min(self.len());
        for (i, slot) in out[..n].iter_mut().enumerate() {
            // SAFETY: 上の区間の不変条件。
            *slot = unsafe { *s.buf[read.wrapping_add(i) & s.mask].get() };
        }
        s.read.store(read.wrapping_add(n), Ordering::Release);
        n
    }
    /// 古い方から最大 n サンプル捨てる。
    pub fn skip(&mut self, n: usize) -> usize {
        let s = &self.0;
        let n = n.min(self.len());
        let read = s.read.load(Ordering::Relaxed);
        s.read.store(read.wrapping_add(n), Ordering::Release);
        n
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overwriting_takes_all_that_is_reserved() {
        let mut buffer = vec![0.5; 100];
        buffer.truncate(10);
        overwrite_all(&mut buffer);
        assert!(buffer.is_empty() && buffer.capacity() >= 100);
        // SAFETY: overwrite_all が確保してある分すべてに書いている。
        unsafe { buffer.set_len(100) };
        assert!(buffer.iter().all(|v| *v == 0.0));
    }
}
