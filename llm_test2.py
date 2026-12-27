import os
from openai import OpenAI
import jieba

# 读取txt文件，带异常捕获
def safe_read_txt(file_path):
    try:
        with open(file_path, "r", encoding="utf-8") as file:
            content = file.read()
        return content
    except FileNotFoundError:
        print("错误：文件不存在")
        return ""
    except UnicodeDecodeError:
        print("错误：文件编码不是utf-8")
        return ""
    except Exception as e:
        print(f"读取文件未知错误:{e}")
        return ""

#文本切片，按句号分割，存储文本+来源
#文本切片，按句号分割，优化版：合并短句，避免碎片切片，入参、返回格式和原来完全一致
def split_content(text, source_name):
    chunk_list = text.split("。")
    result = []
    buffer = ""  #使用buffer缓存句子，用来合并短句
    min_len = 20
    max_len = 50
    for seg in chunk_list:
        clean_seg = seg.strip()
        if clean_seg == "":
            continue
        clean_seg = clean_seg + "。"
        # 加上当前句子后不超上限，就放进缓存
        if len(buffer + clean_seg) <= max_len:
            buffer += clean_seg
        else:
            # 缓存够长再存入结果，太短就继续拼接
            if len(buffer) >= min_len:
                chunk_dict = {"text": buffer.strip(), "source": source_name}
                result.append(chunk_dict)
            buffer = clean_seg
    # 循环结束，处理剩下的缓存
    if buffer and len(buffer) >= min_len:
        chunk_dict = {"text": buffer.strip(), "source": source_name}
        result.append(chunk_dict)
    return result

#保存切片到文件
def save_chunks(chunk_list, save_path):
    with open(save_path, "w", encoding="utf-8") as file:
        for chunk in chunk_list:
            txt = chunk.get("text")
            file.write(txt + "\n")
    print(f"切片已保存至：{save_path}")

# jieba关键词检索：改动！现在返回完整字典（text+source+score），不只返回文字
def search_chunk(chunks, question, top_n=2):
    stop_words = {"的", "了", "吗", "？", "什么", "怎么","是","就","都","也","和","有","在"}
    words = jieba.lcut(question)
    keywords = [w for w in words if w not in stop_words and len(w) >1]
    if not keywords:
        return []
    hit_result = []
    for item in chunks:
        text = item["text"]
        hit_count = sum(1 for kw in keywords if kw in text)
        if hit_count > 0:
            hit_result.append({"text":text, "source": item["source"], "score":hit_count})
    hit_result.sort(key=lambda x:x["score"], reverse=True)
    if len(hit_result) == 0:
        return []
    return hit_result[:top_n]

#调用LLM，形参改成hit_chunks，匹配检索返回的数据结构
def llm_answer(question, hit_chunks,client):
    if not hit_chunks:
        return "文档中没有找到相关信息，无法回答。"
    # 拼接上下文，带上来源
    context_list = [f"【来源：{c['source']}】{c['text']}" for c in hit_chunks]
    context_text = "\n".join(context_list)
    prompt = f"""请严格基于下面文档内容回答问题，禁止编造文档不存在的信息。
文档参考内容：
{context_text}
用户提问：{question}
"""
    try:
        res = client.chat.completions.create(
            model="deepseek-chat",
            messages=[{"role":"user", "content":prompt}]
        )
        return res.choices[0].message.content
    except Exception as e:
        return f"大模型调用失败：{e}"


# ============主执行逻辑，包进if __name__ == "__main__" ============
if __name__ == "__main__":
    # 初始化DeepSeek客户端，放到main里面，面试更规范
    client = OpenAI(
        api_key=os.getenv("DEEPSEEK_API_KEY"),
        base_url="https://api.deepseek.com"
    )

    file_text = safe_read_txt(r"C:\Users\24654\Desktop\test.txt")
    if not file_text:
        print("文档读取为空，程序退出")
    else:
        chunk_result = split_content(file_text, "test.txt")
        print("√完成切片，切片列表:")
        print(chunk_result)
        save_chunks(chunk_result,"output.txt")

        # 交互式问答（新加，可选，不想用可以注释掉，换回你固定提问）
        print("\n==== RAG问答，输入exit退出 ====")
        while True:
            user_q = input("请输入问题：")
            if user_q == "exit":
                break
            related_chunks = search_chunk(chunk_result, user_q)
            final_ans = llm_answer(user_q, related_chunks, client)
            print("\n大模型回答：")
            print(final_ans)
            print("-"*40)
