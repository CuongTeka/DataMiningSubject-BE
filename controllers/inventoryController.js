const inventoryService = require("../services/inventoryService");

// GET /inventory
exports.getAll = (req, res, next) => {
  const { page = 1, limit = 50, sku, month_key } = req.query;
  const query = {};
  if (sku) query.sku = sku;
  if (month_key) query.month_key = month_key;

  inventoryService.findAll(query, parseInt(page), parseInt(limit))
    .then(({ total, items }) => {
      res.json({ total, page: parseInt(page), limit: parseInt(limit), data: items });
    })
    .catch(next);
};

// POST /inventory
exports.create = (req, res, next) => {
  inventoryService.create(req.body)
    .then((item) => {
      res.status(201).json({ message: "Inventory item created", data: item });
    })
    .catch(next);
};

// PUT /inventory/:id
exports.update = (req, res, next) => {
  inventoryService.updateById(req.params.id, req.body)
    .then((item) => {
      if (!item) return res.status(404).json({ message: "Inventory item not found" });
      res.json({ message: "Inventory item updated", data: item });
    })
    .catch(next);
};

// DELETE /inventory/:id
exports.remove = (req, res, next) => {
  inventoryService.deleteById(req.params.id)
    .then((item) => {
      if (!item) return res.status(404).json({ message: "Inventory item not found" });
      res.json({ message: "Inventory item deleted" });
    })
    .catch(next);
};
