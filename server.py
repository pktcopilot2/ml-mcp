"""MCP server for plug-and-play ML model training/prediction over local
CSV datasets.

Diporting dari prototipe mcp-chatbot-multi (model_factory.py + sensor_ml.py
+ code_executor.py) mengikuti pola grk-mcp/idms_mcp/irim-mcp/docs-mcp:
exposes tools over stdio untuk Claude Code / Claude Desktop. Logika tool
sesungguhnya ada di tools.py, dipakai bersama http_api.py (bridge HTTP yang
dipakai aplikasi Laravel chatbot-ai) supaya kedua transport tidak pernah
berbeda perilaku — kecuali execute_python, yang sengaja HANYA didaftarkan
di sini (lihat docstring-nya di tools.py).
"""

from mcp.server.fastmcp import FastMCP

import tools

mcp = FastMCP(
    "ml",
    instructions=(
        "Tools untuk melatih dan memakai model machine learning plug-and-play "
        "atas dataset. Dataset bisa berupa file CSV lokal (lihat "
        "list_datasets()) ATAU data yang ditarik dari MCP server lain di "
        "tengah percakapan lalu dikirim ke sini lewat "
        "ingest_dataset(name, records) — dua-duanya jadi dataset bernama "
        "yang dipakai sama persis oleh tool lain. Mulai dari list_datasets() "
        "untuk melihat dataset yang sudah ada, atau ingest_dataset() kalau "
        "datanya baru ditarik dari MCP lain, lalu get_dataset_summary(dataset) "
        "untuk melihat kolom-kolomnya. Panggil list_ml_catalog() untuk "
        "melihat task (forecast/regression/classification/anomaly) dan "
        "algoritma yang bisa dipakai, lalu train_model(...) untuk melatih "
        "dan predict_with_model(model_key) untuk memprediksi. "
        "list_trained_models() menampilkan model yang sudah dilatih, "
        "delete_dataset/delete_model untuk membersihkan yang tidak dipakai "
        "lagi. Untuk analisis/ML dinamis yang tidak tercakup tool di atas, "
        "pakai execute_python(code, dataset)."
    ),
)

mcp.tool()(tools.list_datasets)
mcp.tool()(tools.get_dataset_summary)
mcp.tool()(tools.ingest_dataset)
mcp.tool()(tools.delete_dataset)
mcp.tool()(tools.list_ml_catalog)
mcp.tool()(tools.train_model)
mcp.tool()(tools.predict_with_model)
mcp.tool()(tools.list_trained_models)
mcp.tool()(tools.delete_model)
mcp.tool()(tools.execute_python)


if __name__ == "__main__":
    mcp.run()
