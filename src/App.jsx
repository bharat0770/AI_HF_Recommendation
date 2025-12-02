import { useEffect, useState } from 'react'
import './App.css'
import { HfInference } from "@huggingface/inference";

// Initialize Hugging Face
const hf = new HfInference(import.meta.env.VITE_HF_TOKEN);

const items = [
  { name: "Gaming Laptop with RTX graphics", price: 50000, category: "electronics" },
  { name: "Office Laptop lightweight", price: 40000, category: "electronics" },
  { name: "Wireless Bluetooth Headphones", price: 2000, category: "electronics" },
  { name: "RGB Gaming Mouse", price: 700, category: "electronics" },
  { name: "Portable Laptop Stand", price: 800, category: "electronics" },
  { name: "Smartphone 5G", price: 30000, category: "electronics" },
];

// Cosine similarity function
function cosineSimilarity(a, b) {
  const dot = a.reduce((sum, val, i) => sum + val * b[i], 0);
  const magA = Math.sqrt(a.reduce((sum, val) => sum + val ** 2, 0));
  const magB = Math.sqrt(b.reduce((sum, val) => sum + val ** 2, 0));
  return dot / (magA * magB);
}

function App() {
  const [recommendations, setRecommendations] = useState([]);

  useEffect(() => {
    console.log("Hugging Face API Key Loaded:", import.meta.env.VITE_HF_TOKEN);
  }, []);

  const recommend = async (item) => {
    console.log("Selected:", item.name);

    // Generate embedding of selected item
    const selectedEmbedding = await hf.featureExtraction({
      model: "sentence-transformers/all-MiniLM-L6-v2",
      inputs: item.name,
    });

    const recs = [];

    for (let i of items) {
      if (i.name === item.name) continue;

      const embed = await hf.featureExtraction({
        model: "sentence-transformers/all-MiniLM-L6-v2",
        inputs: i.name,
      });

      recs.push({
        item: i,
        score: cosineSimilarity(selectedEmbedding, embed),
      });
    }

    // Sort by highest similarity score
    recs.sort((a, b) => b.score - a.score);
    setRecommendations(recs.slice(0, 3)); // Top 3 recommendations
  };

  return (
    <>
      <h2>AI Product Recommendation System</h2>

      <h3>Products</h3>
      <div style={{ display: "flex", gap: "10px", flexWrap: "wrap" }}>
        {items.map((i, idx) => (
          <div key={idx}
            onClick={() => recommend(i)}
            style={{ padding: "10px", border: "1px solid gray", borderRadius: "8px", cursor: "pointer" }}
          >
            <p><strong>{i.name}</strong></p>
            <p>Price: ₹{i.price}</p>
          </div>
        ))}
      </div>

      {recommendations.length > 0 && (
        <>
          <h3>Recommended for you:</h3>
          <ul>
            {recommendations.map((r, index) => (
              <li key={index}>
                {r.item.name} — Similarity: {r.score.toFixed(2)}
              </li>
            ))}
          </ul>
        </>
      )}
    </>
  );
}

export default App;
