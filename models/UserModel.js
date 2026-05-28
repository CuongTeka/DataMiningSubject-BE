const mongoose = require("mongoose");

// ============================================================================
// USERS COLLECTION SCHEMA
// ============================================================================

const usersSchema = new mongoose.Schema(
  {
    user_id: {
      type: String,
      required: true,
      unique: true,
      trim: true,
    },

    demographics: {
      age: {
        type: Number,
        min: 0,
        max: 150,
        default: null,
      },

      age_group: {
        type: String,
        enum: ["young", "middle", "senior"],
        default: null,
      },

      has_age_data: {
        type: Boolean,
        default: false,
      },
    },

    location: {
      raw: {
        type: String,
        default: "",
      },

      normalized_city: {
        type: String,
        trim: true,
      },

      country_code: {
        type: String,
        default: "",
      },

      features: {
        has_country_flag: {
          type: Boolean,
          default: false,
        },
        region_code: {
          type: String,
          default: "",
        },
      },
    },

    preferences: [
      {
        type: String,
        trim: true,
      },
    ],

    // ---- K-Means Clustering on user demographics ----
    cluster_id: {
      type: Number,
      default: null,
    },
    cluster_label: {
      type: String,
      default: null,
    },

    createdAt: {
      type: Date,
      default: Date.now,
    },
    updatedAt: {
      type: Date,
      default: Date.now,
      index: true,
    },
  },
  {
    collection: "users",
    timestamps: true,
  },
);

// usersSchema.index({ user_id: 1 }, { unique: true });
// usersSchema.index("location.features.has_country_flag");    // Removed: never queried
// usersSchema.index("location.normalized_city", { text: true });  // Removed: saves disk space

module.exports = mongoose.model("User", usersSchema);
