import json
import os
import random
import sys
import time
import types
from collections import Counter
from typing import Dict, List, Tuple, Optional

# Mock search_utility BEFORE importing douzero
m = types.ModuleType('search_utility')
def _search_actions(a, b, c, rival_move=None):
    return None
def _select_optimal_path(pl):
    return pl[0] if pl else []
def _check_42(p):
    return False
m.search_actions = _search_actions
m.select_optimal_path = _select_optimal_path
m.check_42 = _check_42
sys.modules['search_utility'] = m

# 将 model 目录加入路径
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(ROOT_DIR, "data")
DOUZERO_DIR = os.path.join(MODEL_DIR, "douzero")
for p in (MODEL_DIR, DOUZERO_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

import torch
from douzero.env.game import AllEnvCard, InfoSet  # type: ignore
from douzero.env import move_detector as md  # type: ignore
from douzero.env.move_generator import MovesGener  # type: ignore
from douzero.env import move_selector as ms  # type: ignore
from douzero.evaluation.deep_agent import DeepAgent  # type: ignore

# ------------- 基础工具 -------------
def card_to_env(card_id: int) -> int:
    """Botzone 编号转为模型内部点数表示."""
    if 48 <= card_id <= 51:
        return 17
    if card_id == 52:
        return 20  # 小王
    if card_id == 53:
        return 30  # 大王
    return card_id // 4 + 3


def env_to_ids(action_env: List[int], hand_ids: List[int]) -> List[int]:
    """将模型动作(点数)映射回具体牌 id."""
    pool: Dict[int, List[int]] = {}
    for cid in sorted(hand_ids):
        pool.setdefault(card_to_env(cid), []).append(cid)
    chosen: List[int] = []
    for p in sorted(set(action_env)):
        need = action_env.count(p)
        avail = pool.get(p, [])
        if len(avail) < need:
            # 理论上不应发生，除非模型输出了非法动作
            return []
        chosen.extend(avail[:need])
    return chosen


def remove_cards(src: List[int], cards: List[int]) -> List[int]:
    """根据数量删除牌，返回新列表."""
    res = src.copy()
    for c in cards:
        if c in res:
            res.remove(c)
    return res


def is_bomb(action: List[int]) -> bool:
    if not action:
        return False
    a = sorted(action)
    if a == [20, 30]:
        return True
    if len(a) == 4 and len(set(a)) == 1:
        return True
    return False


# ------------- 对手手牌推断 -------------
def infer_opponent_hands(
    remain: List[int],
    played_cards: Dict[str, List[int]],
    counts_left: Dict[str, int],
    action_seq: List[Tuple[str, List[int]]],
    position: str,
    publiccard_env: List[int]
) -> Dict[str, List[int]]:
    """
    基于出牌历史推断对手手牌分布。
    
    推断规则:
    1. 底牌推断: 地主的底牌是公开的，对手知道地主有这些牌
    2. 过牌推断: 如果玩家在能出牌时选择过牌，推断其可能缺少某些牌型
    3. 炸弹推断: 如果某点数已出3张，剩余1张更可能在某个特定玩家手中
    4. 连牌推断: 如果玩家出了顺子/连对，推断其可能有相邻的牌
    5. 大牌推断: 后期出大牌的玩家更可能有控制牌
    """
    card_weights: Dict[str, Dict[int, float]] = {
        pos: {c: 1.0 for c in remain} for pos in ROLE_ORDER if pos != position
    }
    
    # 统计剩余牌中每个点数的数量
    remain_counter = Counter(remain)
    
    # 规则1: 底牌推断 - 地主的底牌是公开的
    # 如果我不是地主，地主更可能有底牌中未出的牌
    if position != "landlord" and publiccard_env:
        for card in publiccard_env:
            if card in remain_counter and remain_counter[card] > 0:
                if "landlord" in card_weights:
                    card_weights["landlord"][card] = card_weights["landlord"].get(card, 1.0) * 2.0
    
    # 规则2: 过牌推断
    # 分析每个玩家的过牌情况
    pass_analysis: Dict[str, List[List[int]]] = {pos: [] for pos in ROLE_ORDER}
    for i, (pos, action) in enumerate(action_seq):
        if not action and i >= 1:  # 过牌
            # 找到需要跟的牌
            for j in range(i - 1, -1, -1):
                if action_seq[j][1]:  # 找到上一个非空出牌
                    pass_analysis[pos].append(action_seq[j][1])
                    break
    
    # 如果玩家过了某种牌型，降低其持有能压过该牌的概率
    for pos, passed_moves in pass_analysis.items():
        if pos == position or pos not in card_weights:
            continue
        for move in passed_moves:
            if not move:
                continue
            move_type = md.get_move_type(move)
            m_type = move_type["type"]
            max_card = max(move) if move else 0
            
            # 过单张: 降低其持有更大单张的概率
            if m_type == md.TYPE_1_SINGLE:
                for card in remain:
                    if card > max_card and card in card_weights[pos]:
                        card_weights[pos][card] *= 0.5
            # 过对子: 降低其持有更大对子的概率
            elif m_type == md.TYPE_2_PAIR:
                for card in remain:
                    if card > max_card and remain_counter.get(card, 0) >= 2:
                        if card in card_weights[pos]:
                            card_weights[pos][card] *= 0.6
            # 过炸弹: 极大降低其持有更大炸弹的概率
            elif m_type == md.TYPE_4_BOMB:
                for card in remain:
                    if card > max_card and remain_counter.get(card, 0) == 4:
                        if card in card_weights[pos]:
                            card_weights[pos][card] *= 0.2
    
    # 规则3: 出牌模式推断
    # 如果玩家出了某点数的3张，剩余的1张更可能在其他玩家手中
    for pos, cards in played_cards.items():
        if pos == position:
            continue
        card_counter = Counter(cards)
        for card, count in card_counter.items():
            if count == 3 and card in remain_counter and remain_counter[card] == 1:
                # 这张牌更可能在其他对手手中
                for other_pos in card_weights:
                    if other_pos != pos and card in card_weights[other_pos]:
                        card_weights[other_pos][card] *= 1.5
                    elif other_pos == pos and card in card_weights[other_pos]:
                        card_weights[other_pos][card] *= 0.5
    
    # 规则4: 连牌推断
    # 如果玩家出了顺子，更可能有相邻点数的牌
    for pos, cards in played_cards.items():
        if pos == position or pos not in card_weights:
            continue
        # 检查是否出过顺子类牌型
        for i, (p, action) in enumerate(action_seq):
            if p != pos or not action:
                continue
            move_type = md.get_move_type(action)
            m_type = move_type["type"]
            if m_type in [md.TYPE_8_SERIAL_SINGLE, md.TYPE_9_SERIAL_PAIR, md.TYPE_10_SERIAL_TRIPLE]:
                sorted_action = sorted(set(action))
                if sorted_action:
                    min_card, max_card = min(sorted_action), max(sorted_action)
                    # 提高相邻牌的权重
                    for adj in [min_card - 1, max_card + 1]:
                        if 3 <= adj <= 14 and adj in card_weights[pos]:  # 3-A的范围
                            card_weights[pos][adj] *= 1.3
    
    # 规则5: 大牌控制推断
    # 分析最近的出牌，后期出大牌的玩家更可能有控制
    high_cards = [14, 15, 17, 20, 30]  # A, 2, 小王, 大王
    recent_actions = action_seq[-6:] if len(action_seq) >= 6 else action_seq
    for pos, action in recent_actions:
        if pos == position or pos not in card_weights or not action:
            continue
        has_high = any(c in high_cards for c in action)
        if has_high:
            # 该玩家可能还有其他大牌
            for card in high_cards:
                if card in remain and card in card_weights[pos]:
                    card_weights[pos][card] *= 1.2
    
    # 基于权重分配手牌
    return distribute_cards_by_weight(remain, card_weights, counts_left, position)


def distribute_cards_by_weight(
    remain: List[int],
    card_weights: Dict[str, Dict[int, float]],
    counts_left: Dict[str, int],
    position: str
) -> Dict[str, List[int]]:
    """根据权重分配剩余牌给对手。"""
    others = {pos: [] for pos in ROLE_ORDER}
    remain_pool = remain.copy()
    random.shuffle(remain_pool)
    
    opponents = [pos for pos in ROLE_ORDER if pos != position]
    
    # 按权重排序每张牌应该给谁
    for card in remain_pool:
        if not opponents:
            break
            
        # 计算每个对手获得这张牌的概率
        total_weight = sum(
            card_weights[pos].get(card, 1.0) 
            for pos in opponents 
            if counts_left[pos] > len(others[pos])
        )
        
        if total_weight == 0:
            # 如果所有对手都满了，找一个还能放的
            for pos in opponents:
                if counts_left[pos] > len(others[pos]):
                    others[pos].append(card)
                    break
            continue
        
        # 根据权重随机选择
        r = random.random() * total_weight
        cumulative = 0
        assigned = False
        for pos in opponents:
            if counts_left[pos] <= len(others[pos]):
                continue
            cumulative += card_weights[pos].get(card, 1.0)
            if r <= cumulative:
                others[pos].append(card)
                assigned = True
                break
        
        if not assigned:
            # 分配给第一个还有空位的对手
            for pos in opponents:
                if counts_left[pos] > len(others[pos]):
                    others[pos].append(card)
                    break
    
    return others


# ------------- 历史与状态构造 -------------
ROLE_ORDER = ["landlord", "landlord_down", "landlord_up"]


def build_history(full_input: Dict, curr_bot_id: int) -> List[List[int]]:
    """按时间顺序展开全部历史（Botzone 原始牌 id）."""
    my_history = full_input["responses"]
    base_history = full_input["requests"][0]["history"]
    # base_history 包含前两手的出牌（如果有）
    # 假设 base_history[0] 是上上家，base_history[1] 是上家
    # 注意：requests[0] 是第一次轮到我，所以之前的 moves 都在 history 里
    # 顺序应该是：... -> [0] -> [1] -> Me
    hist = base_history[2 - curr_bot_id :] # 修正历史截取逻辑?
    # 实际上 Botzone 的 history 是 [prev_prev_move, prev_move]
    # 如果是开局，可能为空。
    # 这里 bot2.py 的逻辑: hist = base_history[2 - curr_bot_id :]
    # 如果 curr_bot_id=0 (Landlord), 2-0=2, hist=base_history[2:] (empty) -> 正确，因为没人出过牌
    # 如果 curr_bot_id=1 (Down), 2-1=1, hist=base_history[1:] (last move only) -> 只有 Landlord 出过
    # 如果 curr_bot_id=2 (Up), 2-2=0, hist=base_history[0:] (both) -> Landlord, Down 都出过
    # 看起来是对的。
    
    # 然后交替添加我的回复和后续请求中的历史
    # requests[i] -> my_history[i] -> requests[i+1]
    # requests[i+1]['history'] 包含 [prev_prev, prev].
    # prev 是 my_history[i] (我的上一步)? 不，是我的下家。
    # 让我们理一下：
    # Req 0: History [A, B]. Me play C (Resp 0).
    # Req 1: History [B, C]? No, History is always last two moves.
    # So Req 1 History is [my_move, next_player_move].
    # So we need to append next_player_move.
    # bot2.py logic:
    # hist.append(my_history[i])
    # hist += full_input["requests"][i + 1]["history"] 
    # Wait, adding BOTH from history?
    # If Req 1 history is [Me, Next], and we add both, we duplicate Me.
    # But bot2.py does: `hist += ...`
    # Let's check bot2.py again.
    # `hist.append(my_history[i])` (Add my move)
    # `hist += full_input["requests"][i + 1]["history"]` (Add [Me, Next])
    # This results in [..., Me, Me, Next]. DUPLICATE!
    # bot2.py logic seems FLAWED if history contains my move.
    # BUT maybe history doesn't contain my move?
    # Botzone docs: "history: 上两家出的牌"
    # If I am 0. 1 plays. 2 plays. Me (0) receives [1, 2].
    # I play 0.
    # 1 plays. 2 plays. Me (0) receives [1, 2].
    # The history I receive NEVER contains my move.
    # So Req 0: [A, B]. I play C.
    # Req 1: [D, E]. (Where D is 1's move, E is 2's move).
    # So sequence is A, B, C, D, E.
    # bot2.py: 
    # hist (init) = [A, B]
    # loop i=0: append C. hist=[A,B,C]. append Req1.history=[D,E]. hist=[A,B,C,D,E].
    # This looks CORRECT!
    
    hist = []
    # 修正初始 history 处理
    # 如果 curr_bot_id = 0 (Landlord), history 应为空 (或者说 request[0] history 应该是 [[], []])
    # 如果 curr_bot_id = 1, history 应有 1 个 (Landlord move)
    # 如果 curr_bot_id = 2, history 应有 2 个 (Landlord, Down)
    # bot2.py: hist = base_history[2 - curr_bot_id :]
    # base_history 来自 requests[0].
    # 如果我是地主(0)，requests[0] history 应该是 [[], []]. 2-0=2. list[2:] is empty. Correct.
    # 如果我是下家(1)，requests[0] history 应该是 [[], Landlord]. 2-1=1. list[1:] is [Landlord]. Correct.
    # 如果我是上家(2)，requests[0] history 应该是 [Landlord, Down]. 2-2=0. list[0:] is all. Correct.
    hist = base_history[2 - curr_bot_id :]
    
    for i in range(len(my_history)):
        hist.append(my_history[i])
        # 下一个 request 的 history 包含了我之后的两家出的牌
        if i + 1 < len(full_input["requests"]):
             hist += full_input["requests"][i + 1]["history"]
    return hist


def build_cards_left(hist_env: List[List[int]]) -> Tuple[Dict[str, int], Dict[str, List[int]], Dict[str, List[int]], List[Tuple[str, List[int]]]]:
    counts = {"landlord": 20, "landlord_down": 17, "landlord_up": 17}
    played: Dict[str, List[int]] = {k: [] for k in counts}
    last_move_dict: Dict[str, List[int]] = {k: [] for k in counts}
    seq: List[Tuple[str, List[int]]] = []
    for idx, act in enumerate(hist_env):
        pos = ROLE_ORDER[idx % 3]
        counts[pos] -= len(act)
        played[pos].extend(act)
        last_move_dict[pos] = act
        seq.append((pos, act))
    for k in counts:
        if counts[k] < 0:
            counts[k] = 0
    return counts, played, last_move_dict, seq


# ------------- 合法动作生成 -------------
def gen_legal_actions(hand_env: List[int], rival_move: List[int]) -> List[List[int]]:
    mg = MovesGener(hand_env)
    rival = md.get_move_type(rival_move)
    r_type = rival["type"]
    r_len = rival.get("len", 1)
    moves: List[List[int]] = []

    if r_type == md.TYPE_0_PASS:
        moves = mg.gen_moves()
    elif r_type == md.TYPE_1_SINGLE:
        moves = ms.filter_type_1_single(mg.gen_type_1_single(), rival_move)
    elif r_type == md.TYPE_2_PAIR:
        moves = ms.filter_type_2_pair(mg.gen_type_2_pair(), rival_move)
    elif r_type == md.TYPE_3_TRIPLE:
        moves = ms.filter_type_3_triple(mg.gen_type_3_triple(), rival_move)
    elif r_type == md.TYPE_4_BOMB:
        moves = ms.filter_type_4_bomb(mg.gen_type_4_bomb() + mg.gen_type_5_king_bomb(), rival_move)
    elif r_type == md.TYPE_5_KING_BOMB:
        moves = []
    elif r_type == md.TYPE_6_3_1:
        moves = ms.filter_type_6_3_1(mg.gen_type_6_3_1(), rival_move)
    elif r_type == md.TYPE_7_3_2:
        moves = ms.filter_type_7_3_2(mg.gen_type_7_3_2(), rival_move)
    elif r_type == md.TYPE_8_SERIAL_SINGLE:
        moves = ms.filter_type_8_serial_single(mg.gen_type_8_serial_single(repeat_num=r_len), rival_move)
    elif r_type == md.TYPE_9_SERIAL_PAIR:
        moves = ms.filter_type_9_serial_pair(mg.gen_type_9_serial_pair(repeat_num=r_len), rival_move)
    elif r_type == md.TYPE_10_SERIAL_TRIPLE:
        moves = ms.filter_type_10_serial_triple(mg.gen_type_10_serial_triple(repeat_num=r_len), rival_move)
    elif r_type == md.TYPE_11_SERIAL_3_1:
        moves = ms.filter_type_11_serial_3_1(mg.gen_type_11_serial_3_1(repeat_num=r_len), rival_move)
    elif r_type == md.TYPE_12_SERIAL_3_2:
        moves = ms.filter_type_12_serial_3_2(mg.gen_type_12_serial_3_2(repeat_num=r_len), rival_move)
    elif r_type == md.TYPE_13_4_2:
        moves = ms.filter_type_13_4_2(mg.gen_type_13_4_2(), rival_move)
    elif r_type == md.TYPE_14_4_22:
        moves = ms.filter_type_14_4_22(mg.gen_type_14_4_22(), rival_move)

    if r_type not in [md.TYPE_0_PASS, md.TYPE_4_BOMB, md.TYPE_5_KING_BOMB]:
        moves += mg.gen_type_4_bomb() + mg.gen_type_5_king_bomb()
    if rival_move:
        moves.append([])

    # 去重并排序
    uniq = []
    seen = set()
    for m in moves:
        key = tuple(sorted(m))
        if key in seen:
            continue
        seen.add(key)
        uniq.append(sorted(m))
    return uniq


# ------------- Agent 缓存 -------------
AGENTS: Dict[str, DeepAgent] = {}


def load_agent(position: str) -> DeepAgent:
    if position in AGENTS:
        return AGENTS[position]
    ckpt_path = ""
    if position == "landlord":
        ckpt_path = os.path.join(MODEL_DIR, "baseline", "resnet", "landlord.ckpt")
    elif position == "landlord_up":
        ckpt_path = os.path.join(MODEL_DIR, "baseline", "resnet", "landlord_up.ckpt")
    elif position == "landlord_down":
        # bot.py line 119: resnet_landlord_down.ckpt
        ckpt_path = os.path.join(MODEL_DIR, "baseline", "resnet", "resnet_landlord_down.ckpt")
        
    agent = DeepAgent(position, ckpt_path)
    AGENTS[position] = agent
    return agent


# ------------- 蒙特卡洛模拟 -------------
MC_SIMULATIONS = 50  # 模拟次数
MC_DEPTH = 6  # 模拟深度（回合数）
MC_TIME_LIMIT = 0.8  # 时间限制（秒）


def sample_opponent_hands(
    remain: List[int],
    counts_left: Dict[str, int],
    position: str,
    card_weights: Optional[Dict[str, Dict[int, float]]] = None
) -> Dict[str, List[int]]:
    """采样一次对手手牌分布。"""
    others = {pos: [] for pos in ROLE_ORDER}
    remain_pool = remain.copy()
    random.shuffle(remain_pool)
    
    opponents = [pos for pos in ROLE_ORDER if pos != position]
    
    if card_weights is None:
        # 简单随机分配
        for pos in opponents:
            take = min(counts_left[pos], len(remain_pool))
            others[pos] = remain_pool[:take]
            remain_pool = remain_pool[take:]
    else:
        # 基于权重分配
        for card in remain_pool:
            available_pos = [p for p in opponents if len(others[p]) < counts_left[p]]
            if not available_pos:
                break
            
            total_weight = sum(card_weights.get(p, {}).get(card, 1.0) for p in available_pos)
            if total_weight == 0:
                chosen = random.choice(available_pos)
            else:
                r = random.random() * total_weight
                cumulative = 0
                chosen = available_pos[0]
                for pos in available_pos:
                    cumulative += card_weights.get(pos, {}).get(card, 1.0)
                    if r <= cumulative:
                        chosen = pos
                        break
            others[chosen].append(card)
    
    return others


def simulate_game(
    my_hand: List[int],
    my_action: List[int],
    opponent_hands: Dict[str, List[int]],
    position: str,
    rival_move: List[int],
    last_two_moves: List[List[int]],
    action_seq: List[Tuple[str, List[int]]],
    played_cards: Dict[str, List[int]],
    publiccard_env: List[int],
    depth: int = MC_DEPTH
) -> float:
    """
    模拟一局游戏，返回我方的收益。
    收益: 赢 = 1.0, 输 = -1.0, 未结束 = 基于剩余牌数的估计值
    """
    # 复制状态
    hands = {pos: cards.copy() for pos, cards in opponent_hands.items()}
    hands[position] = remove_cards(my_hand.copy(), my_action)
    played = {pos: cards.copy() for pos, cards in played_cards.items()}
    seq = action_seq.copy()
    
    # 我先出牌
    played[position].extend(my_action)
    seq.append((position, my_action))
    
    # 检查我是否已经赢了
    if len(hands[position]) == 0:
        return 1.0
    
    # 更新 last_two_moves
    current_last_two = [last_two_moves[1], my_action]
    current_rival = my_action if my_action else (last_two_moves[1] if last_two_moves[1] else last_two_moves[0])
    
    # 下一个玩家
    my_idx = ROLE_ORDER.index(position)
    current_idx = (my_idx + 1) % 3
    
    # 模拟后续回合
    for _ in range(depth):
        current_pos = ROLE_ORDER[current_idx]
        current_hand = hands[current_pos]
        
        if len(current_hand) == 0:
            # 有人已经出完了
            if current_pos == "landlord":
                return -1.0 if position != "landlord" else 1.0
            else:
                return 1.0 if position != "landlord" else -1.0
        
        # 生成合法动作
        legal = gen_legal_actions(current_hand, current_rival)
        if not legal:
            legal = [[]]
        
        # 简单策略：优先出能出完的牌，否则随机选择一个非空动作
        action = []
        
        # 检查是否能一把出完
        for act in legal:
            if act and len(act) == len(current_hand):
                action = act
                break
        
        if not action:
            # 随机选择一个动作（偏好非空动作）
            non_pass = [a for a in legal if a]
            if non_pass and random.random() < 0.7:
                action = random.choice(non_pass)
            elif legal:
                action = random.choice(legal)
        
        # 执行动作
        hands[current_pos] = remove_cards(current_hand, action)
        played[current_pos].extend(action)
        seq.append((current_pos, action))
        
        # 检查是否有人赢了
        if len(hands[current_pos]) == 0:
            if current_pos == "landlord":
                return -1.0 if position != "landlord" else 1.0
            else:
                return 1.0 if position != "landlord" else -1.0
        
        # 更新 rival_move
        current_last_two = [current_last_two[1], action]
        if action:
            current_rival = action
        
        current_idx = (current_idx + 1) % 3
    
    # 模拟未结束，估计收益
    # 基于剩余牌数评估：牌越少越好
    my_remaining = len(hands[position])
    if position == "landlord":
        opp_remaining = min(len(hands["landlord_up"]), len(hands["landlord_down"]))
    else:
        opp_remaining = len(hands["landlord"])
    
    # 归一化差值作为收益估计
    if my_remaining == 0:
        return 1.0
    if opp_remaining == 0:
        return -1.0
    
    return (opp_remaining - my_remaining) / max(opp_remaining + my_remaining, 1) * 0.5


def monte_carlo_evaluate(
    hand_env: List[int],
    legal_actions: List[List[int]],
    remain: List[int],
    counts_left: Dict[str, int],
    position: str,
    rival_env: List[int],
    last_two: List[List[int]],
    action_seq: List[Tuple[str, List[int]]],
    played_cards: Dict[str, List[int]],
    publiccard_env: List[int],
    card_weights: Optional[Dict[str, Dict[int, float]]] = None
) -> Dict[Tuple[int, ...], float]:
    """
    使用蒙特卡洛模拟评估每个动作的期望收益。
    返回: {action_tuple: expected_reward}
    """
    action_rewards: Dict[Tuple[int, ...], List[float]] = {
        tuple(sorted(a)): [] for a in legal_actions
    }
    
    start_time = time.time()
    sim_count = 0
    
    while sim_count < MC_SIMULATIONS and (time.time() - start_time) < MC_TIME_LIMIT:
        # 采样对手手牌
        opponent_hands = sample_opponent_hands(remain, counts_left, position, card_weights)
        opponent_hands[position] = hand_env
        
        # 对每个动作进行模拟
        for action in legal_actions:
            action_key = tuple(sorted(action))
            reward = simulate_game(
                my_hand=hand_env,
                my_action=action,
                opponent_hands=opponent_hands,
                position=position,
                rival_move=rival_env,
                last_two_moves=last_two,
                action_seq=action_seq,
                played_cards=played_cards,
                publiccard_env=publiccard_env
            )
            action_rewards[action_key].append(reward)
        
        sim_count += 1
    
    # 计算平均收益
    avg_rewards = {}
    for action_key, rewards in action_rewards.items():
        if rewards:
            avg_rewards[action_key] = sum(rewards) / len(rewards)
        else:
            avg_rewards[action_key] = 0.0
    
    return avg_rewards


def combine_model_and_mc(
    model_action: List[int],
    model_confidence: float,
    action_list: List[Tuple[List[int], float]],
    mc_rewards: Dict[Tuple[int, ...], float],
    legal_actions: List[List[int]]
) -> List[int]:
    """
    结合模型输出和蒙特卡洛模拟结果选择最佳动作。
    
    策略:
    1. 如果模型置信度很高(>0.8)且MC结果也不错，信任模型
    2. 如果MC发现某动作明显更好，选择MC的结果
    3. 否则加权平均选择
    """
    model_key = tuple(sorted(model_action))
    mc_best_key = max(mc_rewards.keys(), key=lambda k: mc_rewards[k]) if mc_rewards else model_key
    mc_best_action = list(mc_best_key)
    
    # 如果合法动作只有一个，直接返回
    if len(legal_actions) <= 1:
        return legal_actions[0] if legal_actions else []
    
    # 获取MC对模型动作的评价
    model_mc_reward = mc_rewards.get(model_key, 0.0)
    mc_best_reward = mc_rewards.get(mc_best_key, 0.0)
    
    # 情况1: 模型置信度高且MC评价不差
    if model_confidence > 0.8 and model_mc_reward > mc_best_reward - 0.1:
        return model_action
    
    # 情况2: MC发现明显更好的动作
    if mc_best_reward > model_mc_reward + 0.2:
        return mc_best_action
    
    # 情况3: 加权评分选择
    combined_scores: List[Tuple[List[int], float]] = []
    
    # 归一化模型分数
    max_model_score = max(s for _, s in action_list) if action_list else 1.0
    min_model_score = min(s for _, s in action_list) if action_list else 0.0
    model_range = max_model_score - min_model_score if max_model_score > min_model_score else 1.0
    
    # 归一化MC分数
    max_mc = max(mc_rewards.values()) if mc_rewards else 1.0
    min_mc = min(mc_rewards.values()) if mc_rewards else 0.0
    mc_range = max_mc - min_mc if max_mc > min_mc else 1.0
    
    model_weight = 0.6  # 模型权重
    mc_weight = 0.4     # MC权重
    
    for action, model_score in action_list:
        action_key = tuple(sorted(action))
        mc_score = mc_rewards.get(action_key, 0.0)
        
        # 归一化
        norm_model = (model_score - min_model_score) / model_range if model_range > 0 else 0.5
        norm_mc = (mc_score - min_mc) / mc_range if mc_range > 0 else 0.5
        
        combined = model_weight * norm_model + mc_weight * norm_mc
        combined_scores.append((action, combined))
    
    if combined_scores:
        combined_scores.sort(key=lambda x: x[1], reverse=True)
        return combined_scores[0][0]
    
    return model_action


# ------------- 主逻辑 -------------
def main():
    try:
        input_str = sys.stdin.read()
        if not input_str:
            return
        full_input = json.loads(input_str)
    except Exception:
        return

    my_history = full_input["responses"]
    first_req = full_input["requests"][0]
    poker_ids: List[int] = first_req["own"][:]
    history_snapshot = first_req["history"]
    publiccard = first_req.get("publiccard", [])

    # 身份判断：0-地主，1-下家，2-上家
    if len(history_snapshot[0]) == 0:
        curr_bot_id = 1 if len(history_snapshot[1]) != 0 else 0
    else:
        curr_bot_id = 2
    position = ROLE_ORDER[curr_bot_id]

    # 地主手牌需要加上底牌（如果是地主）
    if curr_bot_id == 0:
        for c in publiccard:
            if c not in poker_ids:
                poker_ids.append(c)

    # 根据过往出牌更新手牌（移除自己出过的牌）
    for resp in my_history:
        for cid in resp:
            if cid in poker_ids:
                poker_ids.remove(cid)
    poker_ids.sort()
    hand_env = [card_to_env(c) for c in poker_ids]

    # 构建完整历史（Botzone id）并转为 env 表示
    history_ids = build_history(full_input, curr_bot_id)
    history_env = [[card_to_env(c) for c in h] for h in history_ids]
    counts_left, played_cards, last_move_dict, action_seq = build_cards_left(history_env)

    # 当前需要跟的牌
    last_two_raw = full_input["requests"][-1]["history"]
    last_two = [
        [card_to_env(c) for c in last_two_raw[0]],
        [card_to_env(c) for c in last_two_raw[1]],
    ]
    # rival_env 是上家的出牌。如果上家过，则是上上家的出牌。
    # last_two[1] 是上家，last_two[0] 是上上家。
    rival_env = last_two[1] if last_two[1] else last_two[0]

    # 生成合法动作
    legal_actions_env = gen_legal_actions(hand_env, rival_env)
    if not legal_actions_env:
        print(json.dumps({"response": []}))
        return

    # 估计其他手牌 - 使用推断算法
    # 关键：从全集移除自己的牌和所有已出的牌
    remain = remove_cards(AllEnvCard.copy(), hand_env)
    for act in played_cards.values():
        remain = remove_cards(remain, act)
    
    # 使用对手手牌推断
    publiccard_env = [card_to_env(c) for c in publiccard]
    others = infer_opponent_hands(
        remain=remain,
        played_cards=played_cards,
        counts_left=counts_left,
        action_seq=action_seq,
        position=position,
        publiccard_env=publiccard_env
    )
    others[position] = hand_env

    # 构造 infoset
    infoset = InfoSet(position)
    infoset.player_hand_cards = hand_env
    # other_hand_cards 必须是扁平列表
    infoset.other_hand_cards = [c for p, cards in others.items() if p != position for c in cards]
    infoset.num_cards_left_dict = counts_left
    infoset.three_landlord_cards = [card_to_env(c) for c in publiccard]
    infoset.card_play_action_seq = action_seq
    infoset.last_move = rival_env
    infoset.last_two_moves = last_two
    infoset.last_move_dict = last_move_dict
    infoset.played_cards = played_cards
    infoset.all_handcards = others
    infoset.last_pid = position # 这个字段通常指谁是 acting player，这里是自己
    infoset.bomb_num = sum(1 for act in history_env if is_bomb(act))
    infoset.legal_actions = legal_actions_env

    # 加载模型并决策
    agent = load_agent(position)
    best_action_env, model_confidence, action_list = agent.act(infoset)
    
    # 蒙特卡洛模拟评估
    # 构建用于推断的权重（可选，如果有的话从推断结果提取）
    mc_rewards = monte_carlo_evaluate(
        hand_env=hand_env,
        legal_actions=legal_actions_env,
        remain=remain,
        counts_left=counts_left,
        position=position,
        rival_env=rival_env,
        last_two=last_two,
        action_seq=action_seq,
        played_cards=played_cards,
        publiccard_env=publiccard_env,
        card_weights=None
    )
    
    # 结合模型和蒙特卡洛结果
    final_action = combine_model_and_mc(
        model_action=best_action_env,
        model_confidence=model_confidence,
        action_list=action_list,
        mc_rewards=mc_rewards,
        legal_actions=legal_actions_env
    )

    # 转换回 Botzone ID 并输出
    ids = env_to_ids(final_action, poker_ids)
    if not ids and final_action:
        # 如果转换失败，回退到模型原始输出
        ids = env_to_ids(best_action_env, poker_ids)
    if not ids:
        ids = []
    print(json.dumps({'response': ids}))

if __name__ == '__main__':
    main()
