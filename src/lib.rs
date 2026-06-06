extern crate alloc;

pub struct KvSessionCache {
    /// K-cache: shape [layers, batch, num_heads, head_dim, max_seq_len]
    k_cache: Vec<f32>,
    /// V-cache: shape [layers, batch, num_heads, max_seq_len, head_dim]
    v_cache: Vec<f32>,
    /// Dimensions
    layers: usize,
    batch: usize,
    num_heads: usize,
    head_dim: usize,
    max_seq_len: usize,
    current_token_pos: usize,
}

impl KvSessionCache {
    /// Khởi tạo vùng đệm KV sạch - Cấp phát một lần duy nhất (Pre-allocated)
    pub fn new(layers: usize, batch: usize, heads: usize, head_dim: usize, max_seq_len: usize) -> Self {
        let k_total_size = layers * batch * heads * head_dim * max_seq_len;
        let v_total_size = layers * batch * heads * max_seq_len * head_dim;
        Self {
            k_cache: vec![0.0; k_total_size], // Khởi tạo vùng đệm phẳng tinh khiết
            v_cache: vec![0.0; v_total_size],
            layers,
            batch,
            num_heads: heads,
            head_dim,
            max_seq_len,
            current_token_pos: 0,
        }
    }

    /// KỶ LUẬT LAZY TYPE: Chỉ chèn ma trận của Token mới vào đúng toạ độ con trỏ
    pub fn append_kv_slice(&mut self, layer_idx: usize, batch_idx: usize, head_idx: usize, new_k: &[f32], new_v: &[f32]) -> Result<(), &'static str> {
        if self.current_token_pos >= self.max_seq_len {
            return Err("KV Cache vượt ngưỡng giới hạn Context - Kích hoạt cơ chế Rolling Buffer");
        }

        // Validate dimensions
        if new_k.len() != self.head_dim || new_v.len() != self.head_dim {
            return Err("Kích thước K/V không khớp với head_dim");
        }

        // Tính toán vị trí Offset cho K-cache: [layers, batch, num_heads, head_dim, max_seq_len]
        let k_offset = ((layer_idx * self.batch + batch_idx) * self.num_heads + head_idx) * self.head_dim * self.max_seq_len
                        + self.current_token_pos * self.head_dim;
        
        // Tính toán vị trí Offset cho V-cache: [layers, batch, num_heads, max_seq_len, head_dim]
        let v_offset = ((layer_idx * self.batch + batch_idx) * self.num_heads + head_idx) * self.max_seq_len * self.head_dim
                        + self.current_token_pos * self.head_dim;
        
        // Ghi trực tiếp vào mảng phẳng, bỏ qua mọi thao tác lọc hay allocation phức tạp
        self.k_cache[k_offset..k_offset + new_k.len()].copy_from_slice(new_k);
        self.v_cache[v_offset..v_offset + new_v.len()].copy_from_slice(new_v);

        Ok(())
    }

    /// Cập nhật vị trí con trỏ sau khi kết thúc chu kỳ sinh từ
    pub fn increment_position(&mut self) {
        if self.current_token_pos < self.max_seq_len {
            self.current_token_pos += 1;
        }
        // Optionally implement rolling buffer here when full
    }

    /// Khôi phục trạng thái bộ đệm (Xóa dấu vết nhận thức cũ mà không giải phóng RAM)
    pub fn reset_session(&mut self) {
        self.current_token_pos = 0; // Chỉ reset con trỏ index, giữ nguyên vật liệu bộ đệm
    }

    /// Lấy chiều dài context hiện tại
    pub fn current_len(&self) -> usize {
        self.current_token_pos
    }

    /// Kiểm tra xem cache đã đầy chưa
    pub fn is_full(&self) -> bool {
        self.current_token_pos >= self.max_seq_len
    }
}

/// Enum để chỉ ra các chính sách khác nhau khi KV Cache đầy
pub enum FullCachePolicy {
    /// Dừng và báo lỗi (mặc định)
    Error,
    /// Xoay vòng (Rolling Buffer) - ghi đè từ đầu
    RollOver,
    /// Nén ngữ cảnh (Context Compression) - chỉ áp dụng ở một số tier
    ContextCompression,
}

impl KvSessionCache {
    /// Thêm chính sách khi cache đầy (mở rộng chức năng)
    #[cfg(not(feature = "no_std"))]
    pub fn append_with_policy(&mut self, layer_idx: usize, batch_idx: usize, head_idx: usize, new_k: &[f32], new_v: &[f32], policy: FullCachePolicy) -> Result<(), &'static str> {
        if self.current_token_pos >= self.max_seq_len {
            match policy {
                FullCachePolicy::Error => return Err("KV Cache vượt ngưỡng giới hạn Context"),
                FullCachePolicy::RollOver => {
                    // Quay lại đầu và ghi đè
                    self.current_token_pos = 0;
                }
                FullCachePolicy::ContextCompression => {
                    // Trong thực tế, đây sẽ kích hoạt cơ chế nén ngữ cảnh
                    // Ở đây chúng ta chỉ đơn giản là reset để đơn giản hoá
                    self.current_token_pos = 0;
                }
            }
        }

        // Validate dimensions
        if new_k.len() != self.head_dim || new_v.len() != self.head_dim {
            return Err("Kích thước K/V không khớp với head_dim");
        }

        // Tính toán vị trí Offset cho K-cache: [layers, batch, num_heads, head_dim, max_seq_len]
        let k_offset = ((layer_idx * self.batch + batch_idx) * self.num_heads + head_idx) * self.head_dim * self.max_seq_len
                        + self.current_token_pos * self.head_dim;
        
        // Tính toán vị trí Offset cho V-cache: [layers, batch, num_heads, max_seq_len, head_dim]
        let v_offset = ((layer_idx * self.batch + batch_idx) * self.num_heads + head_idx) * self.max_seq_len * self.head_dim
                        + self.current_token_pos * self.head_dim;
        
        // Ghi trực tiếp vào mảng phẳng, bỏ qua mọi thao tác lọc hay allocation phức tạp
        self.k_cache[k_offset..k_offset + new_k.len()].copy_from_slice(new_k);
        self.v_cache[v_offset..v_offset + new_v.len()].copy_from_slice(new_v);

        // Cập nhật vị trí (trừ khi là RollOver và chúng ta sẽ reset ở trên)
        if !(matches!(policy, FullCachePolicy::RollOver) && self.current_token_pos == 0) {
            self.current_token_pos += 1;
        }

        Ok(())
    }
}