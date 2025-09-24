# 跌倒偵測告警（辨識視圖 + 串流 + 警報）

- Monitor1 顯示辨識視圖（MediaPipe 骨架 + bbox + 狀態字樣），FALLEN 時畫面紅色覆蓋與大字警示。
- SSE 收到 alert 事件時，前端觸發 **紅色閃爍 + 嗶聲** 警報（8 秒）。
- Telegram 推播：「`⚠️ 跌倒警報 | ROOM_NAME` / `ROOM_NAME 有人摔倒`」。

其餘安裝、設定與啟動流程與前版相同。
