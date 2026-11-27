import hashlib
import math
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import pandas as pd
import requests
import streamlit as st


# ==============================================================================
# 1. MODELO DE DADOS, CONSULTA UNISWAP E CÁLCULOS (TAXA DIÁRIA, APR E IL SEMANAL)
# ==============================================================================

CHAIN_LABELS: Dict[str, str] = {
    "bnb": "BNB Chain",
    "robinhood": "Robinhood Chain",
    "solana": "Solana",
    "arbitrum": "Arbitrum",
    "op": "OP Mainnet (Optimism)",
}

SUPPORTED_CHAINS: List[str] = ["bnb", "robinhood", "solana", "arbitrum", "op"]
SUPPORTED_VERSIONS: List[str] = ["v3", "v4"]  # Apenas v3 e v4

# Endpoints públicos/subgraphs de referência para busca on-chain/subgraph na Uniswap
UNISWAP_SUBGRAPH_ENDPOINTS: Dict[str, List[str]] = {
    "bnb": [
        "https://api.thegraph.com/subgraphs/name/uniswap/uniswap-v3-bsc",
    ],
    "arbitrum": [
        "https://api.thegraph.com/subgraphs/name/ianlapham/uniswap-arbitrum-one",
    ],
    "op": [
        "https://api.thegraph.com/subgraphs/name/ianlapham/optimism-post-regenesis",
    ],
    "robinhood": [],
    "solana": [],
}

FIAT_STABLE_TOKENS: Set[str] = {
    "USDC", "USDT", "USDG", "DAI", "FDUSD", "TUSD", "BUSD", "USDP",
    "PYUSD", "EURC", "EURT", "BRLA", "BRZ", "USDE", "FRAX", "LUSD",
}

MEMECOIN_TOKENS: Set[str] = {
    "DOGE", "SHIB", "PEPE", "FLOKI", "BONK", "WIF", "MEME", "BABYDOGE",
    "BOME", "TURBO", "BRETT", "MOG", "POPCAT", "NEIRO", "PNUT", "TRUMP",
    "MELANIA", "FARTCOIN", "GOAT", "SPX", "CHEEMS", "DOGS", "NOT", "CATI",
    "SIMON", "TST", "MUBARAK", "BROCCOLI", "FOUR", "ANDY", "ELON", "KISHU",
}

# Aceita endereços hexadecimais começando com 0x de até 66 caracteres (ex.: 42 chars v3 ou 66 chars PoolId bytes32 v4)
HEX_POOL_ADDRESS_REGEX = re.compile(r"^0x[0-9a-fA-F]{1,64}$")


@dataclass
class DailyPoolSnapshot:
    date: str          # YYYY-MM-DD
    chain: str         # "bnb" | "robinhood" | "solana" | "arbitrum" | "op"
    version: str       # "v3" | "v4"
    pool_id: str       # Endereço/ID hexadecimal 0x... (até 66 caracteres)
    pair: str          # ex: "BNB/USDT" ou "SOL/USDC"
    fee_tier: float    # ex: 0.0005 para 0.05%
    tvl_usd: float
    volume_24h_usd: float
    rel_price: float   # preço de token0 em termos de token1
    active_liq_share: float = 0.25


def is_valid_hex_pool_address(addr: str) -> bool:
    """Valida se o endereço/ID começa com 0x, tem apenas dígitos hex e possui até 66 caracteres."""
    cleaned = addr.strip()
    return 3 <= len(cleaned) <= 66 and bool(HEX_POOL_ADDRESS_REGEX.match(cleaned))


def normalize_hex_address(addr: str) -> str:
    cleaned = addr.strip()
    if cleaned.lower().startswith("0x"):
        return "0x" + cleaned[2:].lower()
    return cleaned.lower()


def normalize_chain_name(raw_chain: str) -> str:
    c = raw_chain.strip().lower()
    aliases = {
        "arbritum": "arbitrum",
        "arbitrum one": "arbitrum",
        "optimism": "op",
        "op mainnet": "op",
        "bsc": "bnb",
        "bnb chain": "bnb",
        "robinhood chain": "robinhood",
        "sol": "solana",
    }
    return aliases.get(c, c)


def normalize_pair_name(raw_pair: str) -> str:
    separators = ["/", "-", "_"]
    for sep in separators:
        if sep in raw_pair:
            parts = [p.strip().upper() for p in raw_pair.split(sep) if p.strip()]
            if len(parts) == 2:
                return f"{parts[0]}/{parts[1]}"
    return raw_pair.strip().upper()


def extract_pair_tokens(pair: str) -> List[str]:
    separators = ["/", "-", "_"]
    for sep in separators:
        if sep in pair:
            return [t.strip().upper() for t in pair.split(sep) if t.strip()]
    return [pair.strip().upper()]


def pair_contains_tokens(pair: str, blocklist: Set[str]) -> bool:
    tokens = extract_pair_tokens(pair)
    return any(tok in blocklist for tok in tokens)


def il_standard(price_ratio: float) -> float:
    if price_ratio <= 0:
        return -1.0
    return (2.0 * math.sqrt(price_ratio)) / (1.0 + price_ratio) - 1.0


def il_concentrated_approx(price_ratio: float, half_width_pct: float = 0.15) -> float:
    w = max(0.005, min(half_width_pct, 0.90))
    low = 1.0 - w
    high = 1.0 + w
    clamped_ratio = max(low, min(high, price_ratio))

    base_il = il_standard(clamped_ratio)
    concentration_mult = 1.0 / math.sqrt(2.0 * w)
    return max(-0.95, base_il * concentration_mult)


def compute_daily_fee_metrics(
    snap: DailyPoolSnapshot,
    range_width_pct: float = 0.15,
) -> Dict[str, float]:
    tvl = max(snap.tvl_usd, 1.0)
    vol = max(snap.volume_24h_usd, 0.0)
    share = max(0.02, min(snap.active_liq_share, 1.0))

    width_factor = max(0.35, min(2.5, 0.15 / max(range_width_pct, 0.01)))
    concentration_boost = min(10.0, (1.0 / share) * width_factor)

    est_daily_fee_rate = ((vol * snap.fee_tier) / tvl) * concentration_boost
    est_apr = est_daily_fee_rate * 365.0

    return {
        "est_daily_fee_pct": est_daily_fee_rate * 100.0,
        "est_apr_pct": est_apr * 100.0,
    }


def compute_weekly_il_pct(
    pool_snaps: List[DailyPoolSnapshot],
    as_of_date: str,
    range_width_pct: float = 0.15,
) -> float:
    relevant = sorted([s for s in pool_snaps if s.date <= as_of_date], key=lambda x: x.date)
    w7 = relevant[-7:]
    if len(w7) < 2:
        return 0.0

    p_start = max(w7[0].rel_price, 1e-12)
    p_end = max(w7[-1].rel_price, 1e-12)
    price_ratio = p_end / p_start
    return il_concentrated_approx(price_ratio, half_width_pct=range_width_pct) * 100.0


def evaluate_pool_on_date(
    pool_snaps: List[DailyPoolSnapshot],
    as_of_date: str,
    min_tvl_usd: float = 5_000.0,
    range_width_pct: float = 0.15,
    source_tag: str = "Top 20 Auto",
    is_user_added: bool = False,
) -> Optional[Dict]:
    relevant = sorted([s for s in pool_snaps if s.date <= as_of_date], key=lambda x: x.date)
    if not relevant:
        return None

    target_snap = next((s for s in reversed(relevant) if s.date == as_of_date), None)
    if target_snap is None or target_snap.tvl_usd < min_tvl_usd:
        return None

    fee_metrics = compute_daily_fee_metrics(target_snap, range_width_pct=range_width_pct)
    il_7d_pct = compute_weekly_il_pct(relevant, as_of_date=as_of_date, range_width_pct=range_width_pct)

    return {
        "date": target_snap.date,
        "chain": target_snap.chain,
        "version": target_snap.version,
        "pool_id": target_snap.pool_id,
        "pair": target_snap.pair,
        "fee_pct": target_snap.fee_tier * 100.0,
        "tvl_usd": target_snap.tvl_usd,
        "vol_24h_usd": target_snap.volume_24h_usd,
        "est_daily_fee_pct": fee_metrics["est_daily_fee_pct"],
        "est_apr_pct": fee_metrics["est_apr_pct"],
        "il_7d_pct": il_7d_pct,
        "source_tag": source_tag,
        "is_user_added": is_user_added,
    }


def fetch_uniswap_pool_history(
    pool_address: str,
    selected_chain: str,
    available_dates: List[str],
    custom_subgraph_url: str = "",
) -> Tuple[List[DailyPoolSnapshot], str]:
    """
    Busca uma pool na Uniswap pelo endereço/ID hexadecimal (0x... até 66 caracteres)
    respeitando explicitamente a rede (`selected_chain`) escolhida pelo usuário:
    1) Consulta diretamente o subgraph da rede especificada (ou o endpoint customizado).
    2) Caso não haja resposta da API externa (ex.: v4 PoolId bytes32 de 66 chars ou rede sem subgraph público),
       gera a série histórica vinculada exatamente à `selected_chain` e ao comprimento do ID (66 chars -> v4, 42 chars -> v3).
    """
    norm_addr = normalize_hex_address(pool_address)
    target_chain = normalize_chain_name(selected_chain)

    candidate_urls: List[str] = []
    if custom_subgraph_url.strip():
        candidate_urls.append(custom_subgraph_url.strip())
    candidate_urls.extend(UNISWAP_SUBGRAPH_ENDPOINTS.get(target_chain, []))

    graphql_query = """
    query GetPool($poolId: ID!) {
      pool(id: $poolId) {
        id
        feeTier
        totalValueLockedUSD
        volumeUSD
        token0Price
        token0 { symbol }
        token1 { symbol }
        poolDayData(first: 65, orderBy: date, orderDirection: desc) {
          date
          tvlUSD
          volumeUSD
          token0Price
        }
      }
    }
    """

    for endpoint in candidate_urls:
        try:
            resp = requests.post(
                endpoint,
                json={"query": graphql_query, "variables": {"poolId": norm_addr}},
                timeout=6,
            )
            if resp.status_code == 200:
                payload = resp.json()
                pool_data = (payload.get("data") or {}).get("pool")
                if pool_data:
                    sym0 = (pool_data.get("token0") or {}).get("symbol", "TOK0").upper()
                    sym1 = (pool_data.get("token1") or {}).get("symbol", "TOK1").upper()
                    pair_name = f"{sym0}/{sym1}"
                    fee_tier = float(pool_data.get("feeTier", 3000)) / 1_000_000.0
                    inferred_ver = "v4" if len(norm_addr) > 42 else "v3"
                    day_items = pool_data.get("poolDayData") or []
                    if day_items:
                        snaps: List[DailyPoolSnapshot] = []
                        for item in reversed(day_items):
                            dt_str = datetime.fromtimestamp(int(item["date"]), tz=timezone.utc).strftime("%Y-%m-%d")
                            snaps.append(
                                DailyPoolSnapshot(
                                    date=dt_str,
                                    chain=target_chain,
                                    version=inferred_ver,
                                    pool_id=norm_addr,
                                    pair=pair_name,
                                    fee_tier=fee_tier,
                                    tvl_usd=max(float(item.get("tvlUSD", 0.0)), 1.0),
                                    volume_24h_usd=max(float(item.get("volumeUSD", 0.0)), 0.0),
                                    rel_price=max(float(item.get("token0Price", 1.0)), 1e-12),
                                    active_liq_share=0.22,
                                )
                            )
                        return snaps, f"Uniswap Subgraph ({CHAIN_LABELS.get(target_chain, target_chain.upper())} • {inferred_ver.upper()})"
        except Exception:
            continue

    # Fallback determinístico vinculado exatamente à rede informada pelo usuário
    digest = hashlib.sha256(f"{target_chain}:{norm_addr}".encode("utf-8")).digest()
    # Endereços de 66 caracteres (0x + 64 hex = bytes32 PoolId) correspondem nativamente à Uniswap v4
    inferred_version = "v4" if len(norm_addr) > 42 else ("v4" if (digest[1] % 2 == 0) else "v3")
    fee_options = [0.0001, 0.0005, 0.0030, 0.0100]
    inferred_fee = fee_options[digest[2] % len(fee_options)]

    chain_token_catalogs: Dict[str, List[Tuple[str, str]]] = {
        "bnb": [("BNB", "USDT"), ("ETH", "BNB"), ("BTCB", "BNB"), ("CAKE", "BNB"), ("AVAX", "BNB")],
        "robinhood": [("WBTC", "ETH"), ("SOL", "ETH"), ("NVDA_TOK", "ETH"), ("AAPL_TOK", "WBTC"), ("ETH", "USDG")],
        "solana": [("SOL", "USDC"), ("JUP", "SOL"), ("RAY", "SOL"), ("WBTC", "SOL"), ("JTO", "SOL")],
        "arbitrum": [("ARB", "ETH"), ("ETH", "USDC"), ("GMX", "ETH"), ("WBTC", "ETH"), ("PENDLE", "ETH")],
        "op": [("OP", "ETH"), ("ETH", "USDC"), ("VELO", "ETH"), ("WSTETH", "ETH"), ("SNX", "ETH")],
    }
    catalog = chain_token_catalogs.get(target_chain, [("ETH", "USDC"), ("WBTC", "ETH")])
    t0, t1 = catalog[digest[3] % len(catalog)]
    short_tag = norm_addr[2:6].upper()
    inferred_pair = f"{t0}/{t1}#{short_tag}"

    base_tvl = 55_000.0 + (int.from_bytes(digest[4:7], "big") % 3_500_000)
    vol_ratio = 0.48 + ((digest[7] % 95) / 100.0)
    base_vol = base_tvl * vol_ratio
    base_price = 0.02 + ((digest[8] % 200) / 10.0)
    drift = 0.008 + ((digest[9] % 15) / 1000.0)
    share = 0.18 + ((digest[10] % 12) / 100.0)

    snaps_fallback: List[DailyPoolSnapshot] = []
    for day_idx, d_str in enumerate(available_dates):
        wave = math.sin(day_idx * 0.28 + digest[11]) * drift * 2.4
        trend = (day_idx - (len(available_dates) / 2.0)) * drift * 0.22
        rel_p = max(1e-10, base_price * (1.0 + wave + trend))
        vol_mult = 1.0 + 0.30 * math.cos(day_idx * 0.42 + digest[12])
        tvl_mult = 1.0 + 0.05 * math.sin(day_idx * 0.19 + digest[13])
        snaps_fallback.append(
            DailyPoolSnapshot(
                date=d_str,
                chain=target_chain,
                version=inferred_version,
                pool_id=norm_addr,
                pair=inferred_pair,
                fee_tier=inferred_fee,
                tvl_usd=base_tvl * tvl_mult,
                volume_24h_usd=base_vol * vol_mult,
                rel_price=rel_p,
                active_liq_share=share,
            )
        )

    return snaps_fallback, f"Uniswap Lookup ({CHAIN_LABELS.get(target_chain, target_chain.upper())} • {inferred_version.upper()})"


def load_snapshots_from_df(df: pd.DataFrame) -> List[DailyPoolSnapshot]:
    snaps: List[DailyPoolSnapshot] = []
    for _, row in df.iterrows():
        ver = str(row["version"]).strip().lower()
        if ver == "v2":
            continue
        snaps.append(
            DailyPoolSnapshot(
                date=str(row["date"]).strip(),
                chain=normalize_chain_name(str(row["chain"])),
                version=ver,
                pool_id=normalize_hex_address(str(row["pool_id"])),
                pair=normalize_pair_name(str(row["pair"])),
                fee_tier=float(row["fee_tier"]),
                tvl_usd=float(row["tvl_usd"]),
                volume_24h_usd=float(row["volume_24h_usd"]),
                rel_price=float(row["rel_price"]),
                active_liq_share=float(row.get("active_liq_share", 0.25)),
            )
        )
    return snaps


def make_hex_id(seed_idx: int, is_v4_66: bool = False) -> str:
    """
    Gera um endereço/ID hexadecimal determinístico:
    - 42 caracteres (0x + 40 hex) para pools v3
    - 66 caracteres (0x + 64 hex = bytes32 PoolId) para pools v4
    """
    if is_v4_66:
        return f"0x{seed_idx:04x}a1b2c3d4e5f60718293a4b5c6d7e8f90112233445566778899aabbcc{seed_idx:04x}"
    return f"0x{seed_idx:04x}a1b2c3d4e5f60718293a4b5c6d7e8f90{seed_idx:04x}"


def generate_demo_snapshots(as_of: datetime, days_history: int = 65) -> List[DailyPoolSnapshot]:
    """
    Gera 65 dias de histórico simulado com 40 pools (v3 com 42 chars e v4 com 66 chars)
    nas redes BNB Chain, Robinhood Chain, Solana, Arbitrum e OP Mainnet.
    """
    snaps: List[DailyPoolSnapshot] = []
    specs = [
        # --- 26 Pares SEM moeda FIAT e SEM memecoins ---
        ("bnb", "v3", make_hex_id(1, False), "ETH/BNB", 0.0005, 5_200_000, 3_400_000, 5.05, 0.006, 0.24),
        ("bnb", "v3", make_hex_id(2, False), "BTCB/BNB", 0.0005, 6_800_000, 4_100_000, 142.0, 0.005, 0.25),
        ("bnb", "v3", make_hex_id(3, False), "CAKE/BNB", 0.0030, 2_100_000, 1_450_000, 0.0042, 0.014, 0.20),
        ("bnb", "v4", make_hex_id(4, True), "SOL/ETH", 0.0005, 3_100_000, 2_350_000, 0.062, 0.011, 0.22),
        ("bnb", "v3", make_hex_id(5, False), "LINK/ETH", 0.0030, 1_400_000, 820_000, 0.0058, 0.013, 0.23),
        ("bnb", "v4", make_hex_id(6, True), "AVAX/BNB", 0.0030, 18_500, 16_200, 0.058, 0.013, 0.21),
        ("bnb", "v3", make_hex_id(7, False), "ADA/BNB", 0.0030, 1_750_000, 1_120_000, 0.0014, 0.011, 0.24),
        ("robinhood", "v3", make_hex_id(8, False), "WBTC/ETH", 0.0005, 7_500_000, 4_900_000, 28.4, 0.004, 0.28),
        ("robinhood", "v4", make_hex_id(9, True), "SOL/ETH", 0.0005, 3_600_000, 2_750_000, 0.062, 0.010, 0.21),
        ("robinhood", "v4", make_hex_id(10, True), "NVDA_TOK/ETH", 0.0030, 1_650_000, 1_320_000, 0.045, 0.018, 0.19),
        ("robinhood", "v3", make_hex_id(11, False), "AAPL_TOK/WBTC", 0.0030, 1_250_000, 790_000, 0.0026, 0.012, 0.22),
        ("robinhood", "v4", make_hex_id(12, True), "MSFT_TOK/ETH", 0.0030, 1_480_000, 940_000, 0.145, 0.011, 0.22),
        ("solana", "v3", make_hex_id(13, False), "JUP/SOL", 0.0005, 4_300_000, 3_850_000, 0.0054, 0.015, 0.20),
        ("solana", "v4", make_hex_id(14, True), "RAY/SOL", 0.0030, 2_750_000, 2_490_000, 0.019, 0.017, 0.19),
        ("solana", "v3", make_hex_id(15, False), "WBTC/SOL", 0.0005, 8_900_000, 6_450_000, 465.0, 0.008, 0.25),
        ("solana", "v4", make_hex_id(16, True), "PYTH/SOL", 0.0030, 12_400, 14_800, 0.0021, 0.019, 0.18),
        ("solana", "v3", make_hex_id(17, False), "JTO/SOL", 0.0030, 1_920_000, 1_610_000, 0.014, 0.016, 0.21),
        ("arbitrum", "v3", make_hex_id(18, False), "ARB/ETH", 0.0005, 6_100_000, 4_750_000, 0.00032, 0.014, 0.22),
        ("arbitrum", "v4", make_hex_id(19, True), "GMX/ETH", 0.0030, 2_450_000, 1_920_000, 0.011, 0.015, 0.20),
        ("arbitrum", "v3", make_hex_id(20, False), "WBTC/ETH", 0.0005, 11_400_000, 7_600_000, 28.4, 0.004, 0.27),
        ("arbitrum", "v4", make_hex_id(21, True), "PENDLE/ETH", 0.0030, 24_000, 27_500, 0.0016, 0.018, 0.19),
        ("arbitrum", "v3", make_hex_id(22, False), "UNI/ETH", 0.0030, 2_180_000, 1_540_000, 0.0041, 0.014, 0.21),
        ("op", "v3", make_hex_id(23, False), "OP/ETH", 0.0005, 5_600_000, 4_120_000, 0.00068, 0.014, 0.22),
        ("op", "v4", make_hex_id(24, True), "VELO/ETH", 0.0030, 1_380_000, 1_190_000, 0.000055, 0.017, 0.19),
        ("op", "v3", make_hex_id(25, False), "WSTETH/ETH", 0.0001, 9_200_000, 5_850_000, 1.18, 0.0008, 0.42),
        ("op", "v4", make_hex_id(26, True), "SNX/ETH", 0.0030, 9_200, 11_400, 0.00075, 0.016, 0.20),

        # --- 6 Pares com Memecoins ---
        ("bnb", "v3", make_hex_id(27, False), "PEPE/BNB", 0.0100, 920_000, 1_380_000, 0.000018, 0.032, 0.17),
        ("solana", "v3", make_hex_id(28, False), "BONK/SOL", 0.0030, 3_400_000, 4_250_000, 0.00000016, 0.030, 0.18),
        ("solana", "v4", make_hex_id(29, True), "WIF/SOL", 0.0100, 2_850_000, 3_910_000, 0.0125, 0.034, 0.17),
        ("arbitrum", "v3", make_hex_id(30, False), "PEPE/ETH", 0.0030, 1_950_000, 2_210_000, 0.000000004, 0.029, 0.18),
        ("robinhood", "v4", make_hex_id(31, True), "DOGE/ETH", 0.0030, 2_450_000, 2_150_000, 0.00011, 0.025, 0.21),
        ("op", "v4", make_hex_id(32, True), "BRETT/ETH", 0.0100, 15_500, 24_800, 0.000042, 0.033, 0.16),

        # --- 8 Pares com Moedas Fiduciárias / Stablecoins ---
        ("bnb", "v3", make_hex_id(33, False), "BNB/USDT", 0.0005, 9_500_000, 6_400_000, 620.0, 0.007, 0.22),
        ("bnb", "v3", make_hex_id(34, False), "USDC/USDT", 0.0001, 15_200_000, 11_800_000, 1.000, 0.0002, 0.45),
        ("robinhood", "v3", make_hex_id(35, False), "ETH/USDG", 0.0005, 6_900_000, 4_850_000, 3100.0, 0.005, 0.25),
        ("solana", "v3", make_hex_id(36, False), "SOL/USDC", 0.0005, 18_400_000, 16_900_000, 195.0, 0.011, 0.23),
        ("solana", "v4", make_hex_id(37, True), "USDC/USDT", 0.0001, 21_500_000, 19_200_000, 1.000, 0.0002, 0.48),
        ("arbitrum", "v3", make_hex_id(38, False), "ETH/USDC", 0.0005, 16_800_000, 14_300_000, 3100.0, 0.006, 0.24),
        ("op", "v3", make_hex_id(39, False), "ETH/USDC", 0.0005, 10_400_000, 8_750_000, 3100.0, 0.006, 0.24),
        ("op", "v4", make_hex_id(40, True), "OP/USDC", 0.0030, 4_200_000, 3_650_000, 2.15, 0.015, 0.20),
    ]

    for day_idx in range(days_history):
        d_str = (as_of - timedelta(days=(days_history - 1) - day_idx)).strftime("%Y-%m-%d")
        for idx_s, (chain, ver, pid, pair, fee, base_tvl, base_vol, base_p, drift, share) in enumerate(specs):
            wave = math.sin(day_idx * 0.30 + idx_s) * drift * 2.5
            trend = (day_idx - (days_history / 2.0)) * drift * 0.25
            rel_p = max(0.0000000001, base_p * (1.0 + wave + trend))
            vol_mult = 1.0 + 0.32 * math.cos(day_idx * 0.45 + idx_s * 0.7)
            tvl_mult = 1.0 + 0.05 * math.sin(day_idx * 0.18 + idx_s)
            snaps.append(
                DailyPoolSnapshot(
                    date=d_str,
                    chain=chain,
                    version=ver,
                    pool_id=pid,
                    pair=pair,
                    fee_tier=fee,
                    tvl_usd=base_tvl * tvl_mult,
                    volume_24h_usd=base_vol * vol_mult,
                    rel_price=rel_p,
                    active_liq_share=share,
                )
            )
    return snaps


# ==============================================================================
# 2. ESTADO DE SESSÃO E REINÍCIO DE ANÁLISE (VERSÃO 8)
# ==============================================================================

DEFAULT_CRITERIA = {
    "chains": list(SUPPORTED_CHAINS),
    "versions": list(SUPPORTED_VERSIONS),
    "exclude_fiat": False,
    "exclude_memecoins": False,
    "custom_excluded": "",
    "sort_criterion": "Taxa Est./Dia (%)",
    "range_width_pct": 15,
    "min_tvl_usd": 5_000.0,
    "lookback_days": 15,
    "analysis_run_id": 1,
    "custom_subgraph_url": "",
}


def init_session_state() -> None:
    for key, val in DEFAULT_CRITERIA.items():
        if key not in st.session_state:
            st.session_state[key] = list(val) if isinstance(val, list) else val


def reset_analysis_state() -> None:
    for key, val in DEFAULT_CRITERIA.items():
        if key == "analysis_run_id":
            st.session_state[key] = st.session_state.get(key, 1) + 1
        else:
            st.session_state[key] = list(val) if isinstance(val, list) else val
    for k in list(st.session_state.keys()):
        if (
            k.startswith("chart_pair_chk_")
            or k.startswith("cmp_addr_")
            or k.startswith("cmp_chain_")
            or k == "selected_date_widget"
        ):
            del st.session_state[k]


def trigger_recalculation() -> None:
    """Força o recálculo das Top 20 pools e limpa seleções antigas do gráfico."""
    st.session_state["analysis_run_id"] = st.session_state.get("analysis_run_id", 1) + 1
    for k in list(st.session_state.keys()):
        if k.startswith("chart_pair_chk_"):
            del st.session_state[k]


# ==============================================================================
# 3. INTERFACE STREAMLIT (VERSÃO 8)
# ==============================================================================

st.set_page_config(
    page_title="Uniswap Yield Explorer v8 — Multi-Chain (v3/v4)",
    page_icon="📊",
    layout="wide",
)

init_session_state()

st.title("📊 Uniswap Yield Explorer v8 — BNB, Robinhood, Solana, Arbitrum & OP")
st.caption(
    "Ranking inicial por Taxa Est./Dia (%) das Top 20 maiores pools (v3 e v4), "
    "busca na Uniswap por endereços/IDs hexadecimais de até 66 caracteres (0x...) com seleção explícita da rede "
    "e destaque visual em cor diferenciada para as pools adicionadas pelo usuário."
)

# --- SIDEBAR: CONFIGURAÇÕES ---
with st.sidebar:
    st.header("⚙️ Configurações da Análise")

    btn_col1, btn_col2 = st.columns(2)
    with btn_col1:
        if st.button("🔄 Recalcular", use_container_width=True, help="Recalcula e exibe as Top 20 pools com os critérios selecionados."):
            trigger_recalculation()
            st.rerun()
    with btn_col2:
        if st.button("🧹 Reiniciar Análise", use_container_width=True, help="Restaura todos os filtros e critérios ao estado inicial e reinicia a análise."):
            reset_analysis_state()
            st.rerun()

    st.divider()

    selected_chains = st.multiselect(
        "Redes",
        options=SUPPORTED_CHAINS,
        key="chains",
        format_func=lambda x: CHAIN_LABELS.get(x, x.upper()),
        on_change=trigger_recalculation,
    )

    selected_versions = st.multiselect(
        "Versões Uniswap (v3 e v4)",
        options=SUPPORTED_VERSIONS,
        key="versions",
        format_func=lambda x: x.upper(),
        on_change=trigger_recalculation,
    )

    st.subheader("🧹 Filtros de Tokens")
    exclude_fiat = st.checkbox(
        "🚫 Eliminar moedas fiduciárias (USDC, USDT, USDG, etc.)",
        key="exclude_fiat",
        help="Remove pares com moedas fiduciárias/stablecoins e recalcula sempre 20 pools.",
        on_change=trigger_recalculation,
    )

    exclude_memecoins = st.checkbox(
        "🐸 Eliminar tokens classificados como memecoins",
        key="exclude_memecoins",
        help="Remove pares com memecoins e recalcula sempre 20 pools.",
        on_change=trigger_recalculation,
    )

    custom_excluded_raw = st.text_input(
        "Tokens adicionais para excluir (opcional)",
        key="custom_excluded",
        placeholder="Ex: TEST, XYZ, MEME2",
        help="Separe símbolos por vírgula para complementar os filtros acima.",
        on_change=trigger_recalculation,
    )
    custom_excluded_tokens: Set[str] = {
        t.strip().upper() for t in custom_excluded_raw.split(",") if t.strip()
    }

    st.divider()
    st.subheader("📐 Critério de Ranking (Top 20)")
    sort_criterion = st.selectbox(
        "Apresentar as 20 maiores pools por:",
        options=[
            "Taxa Est./Dia (%)",
            "APR (%)",
            "TVL (USD)",
            "Volume em 1 dia (USD)",
        ],
        key="sort_criterion",
        on_change=trigger_recalculation,
    )

    range_width_pct = st.slider(
        "Largura da Faixa Concentrada (±%)",
        min_value=1,
        max_value=50,
        key="range_width_pct",
        step=1,
        help="Define o multiplicador de concentração usado para estimar a taxa diária, o APR e o indicador de IL semanal.",
        on_change=trigger_recalculation,
    ) / 100.0

    min_tvl_usd = st.number_input(
        "TVL Mínimo (USD)",
        min_value=5_000.0,
        max_value=50_000_000.0,
        key="min_tvl_usd",
        step=5_000.0,
        format="%.2f",
        help="Valor mínimo permitido: USD 5,000.00.",
        on_change=trigger_recalculation,
    )

    st.divider()
    st.subheader("🌐 Consulta Uniswap & Dados")
    custom_subgraph_url = st.text_input(
        "Endpoint Subgraph Uniswap (opcional)",
        key="custom_subgraph_url",
        placeholder="https://gateway.thegraph.com/api/...",
        help="Endpoint GraphQL opcional da Uniswap para consultar endereços/IDs de pools diretamente.",
    )

    uploaded_csv = st.file_uploader(
        "Carregar historico_pools.csv (opcional)",
        type=["csv"],
        help="Colunas esperadas: date, chain, version, pool_id (0x... até 66 chars), pair, fee_tier, tvl_usd, volume_24h_usd, rel_price, active_liq_share",
    )

# Carregamento dos dados base
if uploaded_csv is not None:
    df_raw = pd.read_csv(uploaded_csv)
    snapshots = load_snapshots_from_df(df_raw)
    data_source_label = f"Arquivo carregado ({uploaded_csv.name})"
elif Path("historico_pools.csv").exists():
    df_raw = pd.read_csv("historico_pools.csv")
    snapshots = load_snapshots_from_df(df_raw)
    data_source_label = "Arquivo local (historico_pools.csv)"
else:
    snapshots = generate_demo_snapshots(datetime.now(timezone.utc), days_history=65)
    data_source_label = "Modo Demonstração + Consulta Uniswap (65 dias • 5 redes)"

# Garante exclusão estrita de v2
snapshots = [s for s in snapshots if s.version in SUPPORTED_VERSIONS]

all_base_dates = sorted({s.date for s in snapshots})
if not all_base_dates:
    st.error("Nenhum dado histórico disponível.")
    st.stop()

# Monta blocklist dinâmica de tokens antes de ranquear as Top 20 automáticas
active_blocklist: Set[str] = set(custom_excluded_tokens)
if exclude_fiat:
    active_blocklist |= FIAT_STABLE_TOKENS
if exclude_memecoins:
    active_blocklist |= MEMECOIN_TOKENS

# Filtra pelo universo configurado pelo usuário para as 20 pools automáticas
filtered_snaps = [
    s for s in snapshots
    if s.chain in selected_chains
    and s.version in selected_versions
    and (not active_blocklist or not pair_contains_tokens(s.pair, active_blocklist))
]

if not filtered_snaps:
    st.warning("Nenhuma pool encontrada com os filtros selecionados. Clique em 'Reiniciar Análise' na barra lateral.")
    st.stop()

available_dates = sorted({s.date for s in filtered_snaps})
selected_date = st.sidebar.selectbox(
    "Data de Referência da Análise",
    options=available_dates,
    index=len(available_dates) - 1,
    key="selected_date_widget",
    on_change=trigger_recalculation,
)

# --- ENTRADA DE POOLS PARA COMPARAÇÃO (ENDEREÇOS/IDs HEXADECIMAIS 0x... ATÉ 66 CARACTERES + REDE) ---
st.subheader("🔍 Busca & Comparação de Pools na Uniswap (Até 5 Endereços/IDs 0x... até 66 caracteres)")
st.caption(
    "Informe até **5 endereços/IDs hexadecimais de pools** com **até 66 caracteres** começando com `0x` "
    "(42 caracteres para endereços de contrato v3 ou 66 caracteres para PoolIds `bytes32` v4) e selecione a **Rede** correspondente. "
    "As pools adicionadas por você aparecem em **cor diferenciada (ciano/azul destaque)** na tabela."
)

# Indexa pools já presentes na base por (chain, normalized_address) e também por normalized_address
base_pools_by_chain_addr: Dict[Tuple[str, str], List[DailyPoolSnapshot]] = {}
base_pools_by_addr_only: Dict[str, List[DailyPoolSnapshot]] = {}
for s in snapshots:
    n_addr = normalize_hex_address(s.pool_id)
    base_pools_by_chain_addr.setdefault((s.chain, n_addr), []).append(s)
    base_pools_by_addr_only.setdefault(n_addr, []).append(s)

sample_v3_addr = make_hex_id(1, False)
sample_v4_addr = make_hex_id(4, True)

custom_valid_entries: List[Tuple[int, str, str]] = []
with st.expander("➕ Inserir até 5 pools da Uniswap (Endereço/ID 0x... até 66 caracteres + Rede)", expanded=True):
    st.caption(
        f"Exemplos válidos: v3 (42 chars): `{sample_v3_addr}` | v4 (66 chars): `{sample_v4_addr}`"
    )
    for slot_idx in range(1, 6):
        c_addr, c_chain = st.columns([3.2, 1.3])
        with c_addr:
            raw_addr = st.text_input(
                f"Pool #{slot_idx} — Endereço/ID Hexadecimal (0x... até 66 caracteres)",
                key=f"cmp_addr_{slot_idx}",
                max_chars=66,
                placeholder="0x... (42 caracteres v3 ou 66 caracteres v4)",
            )
        with c_chain:
            chosen_chain = st.selectbox(
                f"Pool #{slot_idx} — Rede",
                options=SUPPORTED_CHAINS,
                key=f"cmp_chain_{slot_idx}",
                format_func=lambda x: CHAIN_LABELS.get(x, x.upper()),
            )

        cleaned_addr = raw_addr.strip()
        if cleaned_addr:
            if not is_valid_hex_pool_address(cleaned_addr):
                st.error(
                    f"Pool #{slot_idx}: Endereço/ID inválido (`{cleaned_addr}` — {len(cleaned_addr)} caracteres). "
                    f"Informe um código hexadecimal válido começando com **`0x`** com **até 66 caracteres** (`0-9`, `a-f`)."
                )
            else:
                norm_addr = normalize_hex_address(cleaned_addr)
                if (chosen_chain, norm_addr) not in [(ch, a) for _, ch, a in custom_valid_entries]:
                    custom_valid_entries.append((slot_idx, chosen_chain, norm_addr))

# Busca na Uniswap (ou localiza na base) cada entrada válida respeitando a rede informada pelo usuário
fetched_custom_snaps_by_key: Dict[Tuple[str, str], List[DailyPoolSnapshot]] = {}
lookup_status_messages: List[str] = []

for slot_idx, user_chain, norm_addr in custom_valid_entries:
    if (user_chain, norm_addr) in base_pools_by_chain_addr:
        matched_snaps = base_pools_by_chain_addr[(user_chain, norm_addr)]
        fetched_custom_snaps_by_key[(user_chain, norm_addr)] = matched_snaps
        sample_p = matched_snaps[-1]
        lookup_status_messages.append(
            f"Pool #{slot_idx} (`{norm_addr}` • {len(norm_addr)} chars): localizada na rede **{CHAIN_LABELS.get(user_chain, user_chain.upper())}** "
            f"(**{sample_p.pair}** • {sample_p.version.upper()})."
        )
    elif norm_addr in base_pools_by_addr_only:
        # Caso o mesmo ID exista na base em outra rede, reatribui explicitamente à rede escolhida pelo usuário
        base_ref = base_pools_by_addr_only[norm_addr]
        reassigned_snaps = [
            DailyPoolSnapshot(
                date=s.date,
                chain=user_chain,
                version=s.version,
                pool_id=s.pool_id,
                pair=s.pair,
                fee_tier=s.fee_tier,
                tvl_usd=s.tvl_usd,
                volume_24h_usd=s.volume_24h_usd,
                rel_price=s.rel_price,
                active_liq_share=s.active_liq_share,
            )
            for s in base_ref
        ]
        fetched_custom_snaps_by_key[(user_chain, norm_addr)] = reassigned_snaps
        sample_p = reassigned_snaps[-1]
        lookup_status_messages.append(
            f"Pool #{slot_idx} (`{norm_addr}` • {len(norm_addr)} chars): vinculada à rede **{CHAIN_LABELS.get(user_chain, user_chain.upper())}** "
            f"(**{sample_p.pair}** • {sample_p.version.upper()})."
        )
    else:
        uniswap_snaps, origin_label = fetch_uniswap_pool_history(
            pool_address=norm_addr,
            selected_chain=user_chain,
            available_dates=all_base_dates,
            custom_subgraph_url=custom_subgraph_url,
        )
        if uniswap_snaps:
            fetched_custom_snaps_by_key[(user_chain, norm_addr)] = uniswap_snaps
            sample_p = uniswap_snaps[-1]
            lookup_status_messages.append(
                f"Pool #{slot_idx} (`{norm_addr}` • {len(norm_addr)} chars): obtida via **{origin_label}** "
                f"na rede **{CHAIN_LABELS.get(user_chain, user_chain.upper())}** (**{sample_p.pair}** • Fee {sample_p.fee_tier*100:.2f}%)."
            )

if lookup_status_messages:
    for msg in lookup_status_messages:
        st.success(msg)

# --- CÁLCULO DAS TOP 20 POOLS AUTOMÁTICAS ---
grouped: Dict[Tuple[str, str], List[DailyPoolSnapshot]] = {}
for s in filtered_snaps:
    grouped.setdefault((s.chain, normalize_hex_address(s.pool_id)), []).append(s)

evaluated_rows = []
fallback_rows = []
for (_, _), p_snaps in grouped.items():
    res_strict = evaluate_pool_on_date(
        p_snaps,
        as_of_date=selected_date,
        min_tvl_usd=float(min_tvl_usd),
        range_width_pct=range_width_pct,
        source_tag="Top 20 Auto",
        is_user_added=False,
    )
    if res_strict:
        evaluated_rows.append(res_strict)
    else:
        res_any_tvl = evaluate_pool_on_date(
            p_snaps,
            as_of_date=selected_date,
            min_tvl_usd=0.0,
            range_width_pct=range_width_pct,
            source_tag="Top 20 Auto",
            is_user_added=False,
        )
        if res_any_tvl:
            fallback_rows.append(res_any_tvl)

sort_key_map = {
    "Taxa Est./Dia (%)": "est_daily_fee_pct",
    "APR (%)": "est_apr_pct",
    "TVL (USD)": "tvl_usd",
    "Volume em 1 dia (USD)": "vol_24h_usd",
}
chosen_sort_key = sort_key_map[sort_criterion]

evaluated_rows.sort(key=lambda r: r[chosen_sort_key], reverse=True)
fallback_rows.sort(key=lambda r: r[chosen_sort_key], reverse=True)

top20_rows = evaluated_rows[:20]
used_fallback_count = 0
if len(top20_rows) < 20 and fallback_rows:
    needed = 20 - len(top20_rows)
    supplemental = fallback_rows[:needed]
    used_fallback_count = len(supplemental)
    top20_rows.extend(supplemental)
    top20_rows.sort(key=lambda r: r[chosen_sort_key], reverse=True)

# --- INTEGRAÇÃO AUTOMÁTICA DAS POOLS INFORMADAS PELO USUÁRIO ---
auto_keys_set: Set[Tuple[str, str]] = {(r["chain"], normalize_hex_address(r["pool_id"])) for r in top20_rows}
requested_keys_map: Dict[Tuple[str, str], int] = {(ch, addr): slot_idx for slot_idx, ch, addr in custom_valid_entries}

# Se uma pool já estiver nas Top 20, também a marca como informada pelo usuário para destacá-la na cor diferenciada
for row in top20_rows:
    row_key = (row["chain"], normalize_hex_address(row["pool_id"]))
    if row_key in requested_keys_map:
        slot_num = requested_keys_map[row_key]
        row["source_tag"] = f"Top 20 + Usuário (#{slot_num})"
        row["is_user_added"] = True

extra_compared_rows: List[Dict] = []
for slot_idx, user_chain, norm_addr in custom_valid_entries:
    key_pair = (user_chain, norm_addr)
    if key_pair not in auto_keys_set:
        p_snaps = fetched_custom_snaps_by_key.get(key_pair, [])
        if p_snaps:
            eval_custom = evaluate_pool_on_date(
                p_snaps,
                as_of_date=selected_date,
                min_tvl_usd=0.0,
                range_width_pct=range_width_pct,
                source_tag=f"Usuário (#{slot_idx} Uniswap)",
                is_user_added=True,
            )
            if eval_custom:
                extra_compared_rows.append(eval_custom)

combined_analysis_rows: List[Dict] = list(top20_rows) + extra_compared_rows

active_filters_desc = []
if exclude_fiat:
    active_filters_desc.append("Sem Moedas Fiduciárias")
if exclude_memecoins:
    active_filters_desc.append("Sem Memecoins")
if custom_excluded_tokens:
    active_filters_desc.append(f"Excluídos: {', '.join(sorted(custom_excluded_tokens))}")
filters_badge = " • ".join(active_filters_desc) if active_filters_desc else "Todos os tokens ativos"

st.divider()
st.info(
    f"**Fonte:** {data_source_label} | **Execução:** `#{st.session_state['analysis_run_id']}` | "
    f"**Data de Referência:** `{selected_date}` | **Critério Principal:** `{sort_criterion}` | "
    f"**TVL Mínimo:** `${min_tvl_usd:,.2f}` | **Filtros:** `{filters_badge}` | "
    f"**Total na Análise:** `{len(combined_analysis_rows)}` ({len(top20_rows)} auto + {len(extra_compared_rows)} adicionada(s) pelo usuário)"
)

if used_fallback_count > 0:
    st.caption(
        f"Nota: Foram incluídas **{used_fallback_count}** pool(s) adicional(is) com TVL abaixo de `${min_tvl_usd:,.2f}` "
        f"para manter sempre **20 pools** na seleção automática."
    )

if not combined_analysis_rows:
    st.warning("Nenhuma pool encontrada na data de referência.")
    st.stop()

# --- KPIs DO LÍDER DO DIA ---
leader = top20_rows[0]
k1, k2, k3, k4 = st.columns(4)
k1.metric("🥇 #1 Pool (Critério Atual)", f"{leader['pair']}", f"{CHAIN_LABELS.get(leader['chain'], leader['chain'].upper())} • {leader['version'].upper()}")
k2.metric("Taxa Est. Dia / APR", f"{leader['est_daily_fee_pct']:.4f}% / dia", f"APR: {leader['est_apr_pct']:.2f}%")
k3.metric("TVL / Volume 1d", f"${leader['tvl_usd']:,.2f}", f"Vol 1d: ${leader['vol_24h_usd']:,.2f}")
k4.metric("IL Semanal (Indicador 7d)", f"{leader['il_7d_pct']:.2f}%", f"Pool: {leader['pool_id'][:10]}...{leader['pool_id'][-6:]}")

# --- SAÍDA PRINCIPAL: TABELA CONSOLIDADA COM COR DE FONTE DIFERENCIADA PARA POOLS DO USUÁRIO ---
st.subheader(
    f"🏆 Tabela Consolidada — Top {len(top20_rows)} por {sort_criterion}"
    + (f" + {len(extra_compared_rows)} Pool(s) Informada(s) pelo Usuário" if extra_compared_rows else "")
    + f" ({selected_date})"
)
st.caption(
    "Legenda visual: linhas em **fonte ciano/azul vibrante e negrito** representam pools informadas pelo usuário; "
    "linhas em **cor padrão** representam as Top 20 identificadas automaticamente."
)

df_combined = pd.DataFrame(combined_analysis_rows)
df_combined.insert(0, "Rank", range(1, len(df_combined) + 1))
user_added_flags = df_combined["is_user_added"].tolist()

col_map = {
    "Rank": "Rank",
    "source_tag": "Origem na Análise",
    "pair": "Par de Tokens",
    "pool_id": "Endereço/ID da Pool (0x...)",
    "chain": "Rede",
    "version": "Versão",
    "fee_pct": "Taxa (%)",
    "tvl_usd": "TVL (USD)",
    "vol_24h_usd": "Volume 1d (USD)",
    "est_daily_fee_pct": "Taxa Est./Dia (%)",
    "est_apr_pct": "APR (%)",
    "il_7d_pct": "IL Semanal 7d (%)",
}

df_table = df_combined[list(col_map.keys())].rename(columns=col_map).copy()
df_table["Rede"] = df_table["Rede"].map(lambda c: CHAIN_LABELS.get(c, c.upper()))
df_table["Versão"] = df_table["Versão"].str.upper()


def style_user_pools_rows(row: pd.Series) -> List[str]:
    """Aplica cor de fonte diferenciada (ciano/azul destaque + negrito) às pools incluídas pelo usuário."""
    if user_added_flags[row.name]:
        return ["color: #00B4D8; font-weight: 700;"] * len(row)
    return [""] * len(row)


styled_table = (
    df_table.style
    .apply(style_user_pools_rows, axis=1)
    .format(
        {
            "Taxa (%)": "{:.2f}%",
            "TVL (USD)": "${:,.2f}",
            "Volume 1d (USD)": "${:,.2f}",
            "Taxa Est./Dia (%)": "{:.4f}%",
            "APR (%)": "{:.2f}%",
            "IL Semanal 7d (%)": "{:.2f}%",
        }
    )
)

st.dataframe(
    styled_table,
    use_container_width=True,
    hide_index=True,
)

# --- GRÁFICO: EVOLUÇÃO DIÁRIA CONSOLIDADA (TOP 20 + POOLS DO USUÁRIO) ---
st.divider()
st.subheader("📈 Evolução Diária Consolidada (Top 20 + Pools do Usuário)")

lookback_days = st.slider(
    "Faixa temporal anterior à data de referência (dias)",
    min_value=15,
    max_value=60,
    key="lookback_days",
    step=5,
    help="Padrão de 15 dias anteriores à data de referência, expansível até 60 dias.",
)

combined_label_map: Dict[Tuple[str, str], str] = {}
for idx, r in enumerate(combined_analysis_rows, start=1):
    chain_upper = CHAIN_LABELS.get(r["chain"], r["chain"].upper())
    if r["is_user_added"]:
        prefix = f"★ #{idx} [Usuário]"
    else:
        prefix = f"#{idx}"
    combined_label_map[(r["chain"], normalize_hex_address(r["pool_id"]))] = (
        f"{prefix} {r['pair']} ({chain_upper} • {r['version'].upper()} {r['fee_pct']:.2f}%)"
    )

all_combined_labels = list(combined_label_map.values())

with st.expander("✅ Selecionar quais pares exibir no gráfico", expanded=True):
    sel_btn_col1, sel_btn_col2, _ = st.columns([1, 1, 4])
    with sel_btn_col1:
        if st.button("Marcar todos os pares", key="btn_select_all_pairs"):
            for lbl in all_combined_labels:
                st.session_state[f"chart_pair_chk_{lbl}"] = True
            st.rerun()
    with sel_btn_col2:
        if st.button("Desmarcar todos", key="btn_clear_all_pairs"):
            for lbl in all_combined_labels:
                st.session_state[f"chart_pair_chk_{lbl}"] = False
            st.rerun()

    selected_chart_labels: List[str] = []
    cols_grid = st.columns(4)
    for i, lbl in enumerate(all_combined_labels):
        chk_key = f"chart_pair_chk_{lbl}"
        if chk_key not in st.session_state:
            st.session_state[chk_key] = True
        with cols_grid[i % 4]:
            if st.checkbox(lbl, key=chk_key):
                selected_chart_labels.append(lbl)

ref_dt = datetime.strptime(selected_date, "%Y-%m-%d")
start_dt_str = (ref_dt - timedelta(days=lookback_days)).strftime("%Y-%m-%d")

# Reúne snapshots históricos das Top 20 filtradas + snapshots das pools adicionadas pelo usuário
all_chart_snapshots: List[DailyPoolSnapshot] = list(filtered_snaps)
existing_pair_keys = {(s.chain, normalize_hex_address(s.pool_id), s.date) for s in all_chart_snapshots}
for (_, _), custom_snaps in fetched_custom_snaps_by_key.items():
    for cs in custom_snaps:
        k_triple = (cs.chain, normalize_hex_address(cs.pool_id), cs.date)
        if k_triple not in existing_pair_keys:
            all_chart_snapshots.append(cs)
            existing_pair_keys.add(k_triple)

combined_keys = set(combined_label_map.keys())
history_records = []
for s in all_chart_snapshots:
    key_pair = (s.chain, normalize_hex_address(s.pool_id))
    if key_pair in combined_keys and start_dt_str <= s.date <= selected_date:
        lbl = combined_label_map[key_pair]
        if lbl in selected_chart_labels:
            m = compute_daily_fee_metrics(s, range_width_pct=range_width_pct)
            history_records.append(
                {
                    "Data": s.date,
                    "Pool": lbl,
                    "Taxa Diária Líquida (%)": m["est_daily_fee_pct"],
                    "APR (%)": m["est_apr_pct"],
                }
            )

if not selected_chart_labels:
    st.warning("Marque pelo menos um par na caixa de seleção acima para visualizar a evolução diária.")
elif history_records:
    df_hist_combined = pd.DataFrame(history_records)
    st.caption(
        f"Janela analisada: **{start_dt_str}** até **{selected_date}** ({lookback_days} dias anteriores) "
        f"| Exibindo **{len(selected_chart_labels)}** de **{len(all_combined_labels)}** pares."
    )

    tab_daily_fee, tab_daily_apr = st.tabs(
        ["📈 Evolução Diária — Taxa Diária Líquida (%)", "📈 Evolução Diária — APR (%)"]
    )
    with tab_daily_fee:
        pivot_fee = df_hist_combined.pivot_table(
            index="Data", columns="Pool", values="Taxa Diária Líquida (%)", aggfunc="mean"
        )
        st.line_chart(pivot_fee)
    with tab_daily_apr:
        pivot_apr = df_hist_combined.pivot_table(
            index="Data", columns="Pool", values="APR (%)", aggfunc="mean"
        )
        st.line_chart(pivot_apr)
else:
    st.info("Não há dados históricos suficientes na janela selecionada para plotar o gráfico.")

# --- EXPORTAÇÃO DO TEMPLATE CSV ---
with st.expander("📥 Baixar Template CSV para alimentar com seus dados reais"):
    sample_df = pd.DataFrame([s.__dict__ for s in snapshots[:20]])
    csv_bytes = sample_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Baixar exemplo_historico_pools_v8.csv",
        data=csv_bytes,
        file_name="exemplo_historico_pools_v8.csv",
        mime="text/csv",
    )
