const express = require("express");
const router = express.Router();

const auth = require("../controllers/authController");
const books = require("../controllers/bookController");
const ratings = require("../controllers/ratingController");
const users = require("../controllers/userController");
const inventory = require("../controllers/inventoryController");
const dashboard = require("../controllers/dashboardController");
const { authMiddleware, adminMiddleware } = require("../middleware/authHandler");

// Health check
router.get("/check", (req, res) => {
  res.json({ message: "If you see this message that mean server is in fact NOT dead" });
});

// Auth
router.post("/auth/register", auth.register);
router.post("/auth/login", auth.login);
router.post("/auth/logout", auth.logout);
router.get("/auth/me", authMiddleware, auth.me);

// Books
router.get("/books", authMiddleware, books.getAll);
router.get("/books/:isbn", authMiddleware, books.getOne);
router.post("/books", adminMiddleware, books.create);
router.put("/books/:isbn", adminMiddleware, books.update);
router.delete("/books/:isbn", adminMiddleware, books.remove);

// Ratings
router.get("/ratings", authMiddleware, ratings.getAll);
router.post("/ratings", adminMiddleware, ratings.create);
router.put("/ratings/:id", adminMiddleware, ratings.update);
router.delete("/ratings/:id", adminMiddleware, ratings.remove);

// Users
router.get("/users", authMiddleware, users.getAll);
router.get("/users/:user_id", authMiddleware, users.getOne);
router.post("/users", adminMiddleware, users.create);
router.put("/users/:user_id", adminMiddleware, users.update);
router.delete("/users/:user_id", adminMiddleware, users.remove);

// Inventory
router.get("/inventory", authMiddleware, inventory.getAll);
router.post("/inventory", adminMiddleware, inventory.create);
router.put("/inventory/:id", adminMiddleware, inventory.update);
router.delete("/inventory/:id", adminMiddleware, inventory.remove);

// Dashboard (aggregation endpoints)
router.get("/dashboard/stats", authMiddleware, dashboard.stats);
router.get("/dashboard/clusters", authMiddleware, dashboard.clusters);
router.get("/dashboard/user-clusters", authMiddleware, dashboard.userClusters);
router.get("/dashboard/top-books", authMiddleware, dashboard.topBooks);
router.get("/dashboard/association-rules", authMiddleware, dashboard.associationRules);
router.get("/dashboard/rating-distribution", authMiddleware, dashboard.ratingDistribution);
router.get("/dashboard/year-distribution", authMiddleware, dashboard.yearDistribution);
router.get("/dashboard/top-publishers", authMiddleware, dashboard.topPublishers);

module.exports = router;
