import json
import os
import sqlite3
import time
from typing import Any, Dict, List, Optional

DB_PATH = "data/admin.db"

DEFAULT_CONFIG: Dict[str, Any] = {
    "shop_name": "LiveTalking Shop",
    "viewer_text": "1,2k người xem",
    "promo_top": "Shopee LIVE SIÊU RẺ",
    "promo_sub": "FREESHIP 0Đ",
    "voucher_title": "Mã giảm giá",
    "voucher_value": "Giảm 10%",
    "banner_title": "LIVESTREAM AI 24/7",
    "banner_sub": "SHOPEE LIVE - BÁN HÀNG TỰ ĐỘNG",
    "perks": [
        "Tự động trả lời",
        "AI livestream",
        "Tiết kiệm chi phí",
        "Tăng doanh số",
    ],
    "gift_current": 12,
    "gift_target": 50,
    "gift_countdown_sec": 45,
    "interval_sec": 2.5,
    "loop_247": True,
    "auto_reply_enabled": True,
    "script_lines": [
        "Xin chào cả nhà đã vào phiên live hôm nay của shop, chúc mọi người săn được thật nhiều deal hời nhé!",
        "Hôm nay shop đang có mã giảm giá 10 phần trăm kèm freeship 0 đồng ngay trong giỏ hàng góc dưới màn hình.",
        "Anh chị cần tư vấn giá bán, kích thước hay cách đặt hàng cứ bình luận trực tiếp, trợ lý AI sẽ trả lời ngay lập tức ạ.",
        "Số lượng quà tặng và mã giảm giá trong phiên live có hạn, cả nhà nhanh tay bấm nút mua ngay để không bỏ lỡ nhé!",
    ],
    "faq_rules": [
        {
            "keywords": ["giá", "bao nhiêu", "bn", "tiền"],
            "reply": "Sản phẩm {product_name} hiện đang có giá ưu đãi trên live chỉ {price} thôi ạ! Bạn bấm vào giỏ hàng để áp thêm {voucher} nhé!",
        },
        {
            "keywords": ["ship", "freeship", "vận chuyển", "giao hàng"],
            "reply": "Đơn hàng đặt ngay trong phiên live của {shop_name} được hỗ trợ freeship 0 đồng và giao nhanh toàn quốc bạn nhé!",
        },
        {
            "keywords": ["size", "kích thước", "màu", "còn hàng", "còn không"],
            "reply": "Sản phẩm {product_name} hiện đang có đủ màu và đủ size trong kho ạ. Bạn bấm vào nút Mua ngay để chọn phân loại phù hợp nhé!",
        },
        {
            "keywords": ["mã", "giảm giá", "voucher", "khuyến mãi", "ưu đãi", "quà"],
            "reply": "Bạn nhớ bấm nút Lưu mã {voucher} ở góc phải màn hình để giảm thêm trực tiếp khi thanh toán trên live nhé!",
        },
        {
            "keywords": ["bảo hành", "đổi trả", "chính hãng", "uy tín"],
            "reply": "{shop_name} cam kết hàng chính hãng và hỗ trợ đổi trả miễn phí trong 7 ngày nếu có lỗi, bạn hoàn toàn yên tâm đặt hàng nhé!",
        },
    ],
}

DEFAULT_PRODUCTS: List[Dict[str, Any]] = [
    {
        "name": "Gói Dịch vụ Livestream AI 24/7 Chuyên Nghiệp",
        "price": "1.990.000đ",
        "original_price": "2.990.000đ",
        "badge": "Mall",
        "description": "Tự động livestream bán hàng 24/7, tự trả lời bình luận, không cần thuê MC.",
        "pinned": 1,
    },
    {
        "name": "Áo Thun Form Rộng Cotton Cao Cấp",
        "price": "149.000đ",
        "original_price": "220.000đ",
        "badge": "Flash Sale",
        "description": "Chất vải cotton 100% thoáng mát, đủ size S-M-L-XL.",
        "pinned": 0,
    },
    {
        "name": "Combo Chăm Sóc Da Dưỡng Ẩm Tự Nhiên",
        "price": "289.000đ",
        "original_price": "420.000đ",
        "badge": "Mall",
        "description": "Tặng kèm mặt nạ dưỡng ẩm khi đặt trực tiếp trên livestream.",
        "pinned": 0,
    },
]


def _connect() -> sqlite3.Connection:
    os.makedirs("data", exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_livestream_db() -> None:
    with _connect() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS livestream_config (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                data TEXT NOT NULL,
                updated_at REAL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS livestream_products (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                price TEXT DEFAULT '',
                original_price TEXT DEFAULT '',
                badge TEXT DEFAULT 'Mall',
                description TEXT DEFAULT '',
                pinned INTEGER DEFAULT 0,
                created_at REAL
            )
            """
        )
        row = conn.execute("SELECT id FROM livestream_config WHERE id = 1").fetchone()
        if row is None:
            conn.execute(
                "INSERT INTO livestream_config (id, data, updated_at) VALUES (1, ?, ?)",
                (json.dumps(DEFAULT_CONFIG, ensure_ascii=False), time.time()),
            )
        cnt = conn.execute("SELECT COUNT(*) AS c FROM livestream_products").fetchone()["c"]
        if cnt == 0:
            now = time.time()
            for prod in DEFAULT_PRODUCTS:
                conn.execute(
                    """
                    INSERT INTO livestream_products (name, price, original_price, badge, description, pinned, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        prod["name"],
                        prod["price"],
                        prod["original_price"],
                        prod["badge"],
                        prod["description"],
                        prod["pinned"],
                        now,
                    ),
                )
        conn.commit()


def get_livestream_config() -> Dict[str, Any]:
    init_livestream_db()
    with _connect() as conn:
        row = conn.execute("SELECT data FROM livestream_config WHERE id = 1").fetchone()
    merged = json.loads(json.dumps(DEFAULT_CONFIG))
    if row:
        try:
            saved = json.loads(row["data"])
            if isinstance(saved, dict):
                merged.update(saved)
        except Exception:
            pass
    return merged


def save_livestream_config(patch: Dict[str, Any]) -> Dict[str, Any]:
    init_livestream_db()
    current = get_livestream_config()
    for k, v in (patch or {}).items():
        if k in DEFAULT_CONFIG:
            current[k] = v
    if isinstance(current.get("script_lines"), str):
        current["script_lines"] = [
            ln.strip() for ln in current["script_lines"].splitlines() if ln.strip()
        ]
    if isinstance(current.get("perks"), str):
        current["perks"] = [
            ln.strip() for ln in current["perks"].splitlines() if ln.strip()
        ]
    with _connect() as conn:
        conn.execute(
            """
            INSERT INTO livestream_config (id, data, updated_at)
            VALUES (1, ?, ?)
            ON CONFLICT(id) DO UPDATE SET data=excluded.data, updated_at=excluded.updated_at
            """,
            (json.dumps(current, ensure_ascii=False), time.time()),
        )
        conn.commit()
    return current


def list_products() -> List[Dict[str, Any]]:
    init_livestream_db()
    with _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM livestream_products ORDER BY pinned DESC, id ASC"
        ).fetchall()
    return [dict(r) for r in rows]


def get_pinned_product() -> Optional[Dict[str, Any]]:
    items = list_products()
    if not items:
        return None
    for item in items:
        if item.get("pinned"):
            return item
    return items[0]


def add_product(
    name: str,
    price: str = "",
    original_price: str = "",
    badge: str = "Mall",
    description: str = "",
    pinned: bool = False,
) -> Dict[str, Any]:
    init_livestream_db()
    clean_name = (name or "").strip()
    if not clean_name:
        raise ValueError("Tên sản phẩm không được để trống.")
    with _connect() as conn:
        if pinned:
            conn.execute("UPDATE livestream_products SET pinned = 0")
        cur = conn.execute(
            """
            INSERT INTO livestream_products (name, price, original_price, badge, description, pinned, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                clean_name,
                (price or "").strip(),
                (original_price or "").strip(),
                (badge or "Mall").strip(),
                (description or "").strip(),
                1 if pinned else 0,
                time.time(),
            ),
        )
        new_id = cur.lastrowid
        conn.commit()
        row = conn.execute("SELECT * FROM livestream_products WHERE id = ?", (new_id,)).fetchone()
    return dict(row)


def pin_product(product_id: int) -> Optional[Dict[str, Any]]:
    init_livestream_db()
    with _connect() as conn:
        exists = conn.execute("SELECT id FROM livestream_products WHERE id = ?", (int(product_id),)).fetchone()
        if not exists:
            return None
        conn.execute("UPDATE livestream_products SET pinned = 0")
        conn.execute("UPDATE livestream_products SET pinned = 1 WHERE id = ?", (int(product_id),))
        conn.commit()
        row = conn.execute("SELECT * FROM livestream_products WHERE id = ?", (int(product_id),)).fetchone()
    return dict(row)


def delete_product(product_id: int) -> bool:
    init_livestream_db()
    with _connect() as conn:
        cur = conn.execute("DELETE FROM livestream_products WHERE id = ?", (int(product_id),))
        conn.commit()
        deleted = cur.rowcount > 0
        if deleted:
            pinned = conn.execute("SELECT id FROM livestream_products WHERE pinned = 1").fetchone()
            if not pinned:
                first = conn.execute("SELECT id FROM livestream_products ORDER BY id ASC LIMIT 1").fetchone()
                if first:
                    conn.execute("UPDATE livestream_products SET pinned = 1 WHERE id = ?", (first["id"],))
                    conn.commit()
    return deleted


async def generate_sales_reply(
    comment: str,
    username: str = "Khách hàng",
    llm_client: Any = None,
) -> tuple[str, str]:
    """
    Tạo câu trả lời bán hàng tự động khớp với sản phẩm đang ghim + voucher + FAQ.
    Trả về (reply_text, source) trong đó source là 'faq' | 'llm' | 'fallback'.
    """
    text = (comment or "").strip()
    cfg = get_livestream_config()
    prod = get_pinned_product() or {
        "name": "sản phẩm đang giới thiệu",
        "price": "giá ưu đãi trên live",
        "description": "",
    }

    ctx = {
        "shop_name": cfg.get("shop_name") or "Shop",
        "product_name": prod.get("name") or "sản phẩm này",
        "price": prod.get("price") or "giá ưu đãi trong giỏ hàng",
        "voucher": cfg.get("voucher_value") or "mã giảm giá trên live",
        "username": username or "bạn",
    }

    # 1. Nếu có API key LLM thật (không phải placeholder) -> ưu tiên AI trả lời linh hoạt theo ngữ cảnh sản phẩm
    has_real_llm = bool(
        llm_client is not None
        and getattr(llm_client, "has_valid_key", False)
    )
    if has_real_llm:
        sys_prompt = (
            f"Bạn là MC Livestream bán hàng AI của {ctx['shop_name']}. "
            f"Sản phẩm đang ghim: {ctx['product_name']} (giá {ctx['price']}, mô tả: {prod.get('description', '')}). "
            f"Ưu đãi hiện tại: {ctx['voucher']}, {cfg.get('promo_sub', 'Freeship 0Đ')}. "
            "Hãy trả lời bình luận khách hàng thật tự nhiên, thân thiện, ngắn gọn 1-2 câu bằng tiếng Việt và mời bấm Mua ngay."
        )
        ans = await llm_client.chat(f"{username} hỏi: {text}", system_prompt=sys_prompt)
        if ans:
            return ans, "llm"

    # 2. Khớp luật FAQ thông minh (chạy 0ms offline trên CPU)
    low = text.lower()
    for rule in cfg.get("faq_rules") or []:
        kws = rule.get("keywords") or []
        if any(str(kw).lower() in low for kw in kws if kw):
            tpl = str(rule.get("reply") or "")
            try:
                return tpl.format(**ctx), "faq"
            except Exception:
                return tpl, "faq"

    # 3. Trả lời mặc định thân thiện gắn đúng sản phẩm đang ghim
    return (
        f"Chào {ctx['username']}, cảm ơn bạn đã bình luận! "
        f"Sản phẩm {ctx['product_name']} hiện có giá ưu đãi {ctx['price']} kèm {ctx['voucher']}, "
        "bạn bấm vào giỏ hàng góc dưới để đặt ngay nhé!"
    ), "fallback"
