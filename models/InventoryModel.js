const mongoose = require("mongoose");

// ============================================================================
// INVENTORY COLLECTION SCHEMA
// ============================================================================

const inventorySchema = new mongoose.Schema(
  {
    month_key: {
      type: String,
      required: true, // e.g., "01/2019" - composite key with SKU
    },
    sku: {
      type: String,
      required: true,
    },

    sales_data: {
      qty: {
        type: Number,
        min: 0,
      },
      unit_cost: {
        type: Number,
        min: 0,
      },
      unit_price: {
        type: Number,
        min: 0, // Retail price
      },
      extended_retail: {
        type: Number,
        min: 0,
      },
    },

    metrics: {
      trend_up: { type: Boolean },
      change_percent: { type: Number },
    },

    createdAt: {
      type: Date,
      default: Date.now,
    },
  },
  { collection: "inventory" },
);

// Compound index for time-series queries
inventorySchema.index({ month_key: 1, sku: 1 }, { unique: true });
inventorySchema.index("sales_data.qty", { sparse: true });

module.exports = mongoose.model("Inventory", inventorySchema);
