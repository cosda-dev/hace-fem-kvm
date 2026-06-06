// Page Manager - PagedAttention for KV Cache

const PAGE_SIZE: usize = 4 * 1024 * 1024; // 4MB

pub struct PageManager {
    pub pages: Vec<KvPage>,
}

pub struct KvPage {
    pub data: Vec<f32>,
    pub page_id: usize,
    pub seq_position: usize,
}

impl PageManager {
    pub fn new() -> Self {
        Self { pages: Vec::new() }
    }
    
    pub fn allocate_page(&mut self, position: usize) -> usize {
        let page_id = self.pages.len();
        self.pages.push(KvPage {
            data: vec![0.0f32; PAGE_SIZE / 4], // f32 = 4 bytes
            page_id,
            seq_position: position,
        });
        page_id
    }
}