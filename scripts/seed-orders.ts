import { loadEnvConfig } from "@next/env";
import { getDatabasePool } from "../lib/database";

loadEnvConfig(process.cwd());

async function seedOrders() {
  if (process.env.NODE_ENV === "production" && !process.env.DATABASE_URL) {
    throw new Error("DATABASE_URL must be configured before seeding orders.");
  }
  const pool = getDatabasePool();
  try {
    const result = await pool.query(
      `INSERT INTO orders
         (order_id, amount, currency, days_since_purchase, status, opened)
       VALUES ($1, $2, $3, $4, $5, $6)
       ON CONFLICT (order_id) DO NOTHING`,
      ["123", 5000, "INR", 5, "delivered", false],
    );
    console.info(result.rowCount ? "Demo order inserted." : "Demo order already exists.");
  } finally {
    await pool.end();
  }
}

seedOrders().catch((error: unknown) => {
  console.error(
    "Unable to seed demo orders.",
    error instanceof Error ? error.name : typeof error,
  );
  process.exitCode = 1;
});
