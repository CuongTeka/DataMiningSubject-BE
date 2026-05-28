const Inventory = require("../models/InventoryModel");

exports.findAll = (query, page, limit) => {
  return Inventory.countDocuments(query).exec()
    .then((total) => {
      return Inventory.find(query)
        .skip((page - 1) * limit)
        .limit(limit)
        .exec()
        .then((items) => ({ total, items }));
    });
};

exports.create = (data) => {
  const item = new Inventory(data);
  return item.save();
};

exports.updateById = (id, data) => {
  return Inventory.findByIdAndUpdate(id, data, {
    new: true,
    runValidators: true,
  }).exec();
};

exports.deleteById = (id) => {
  return Inventory.findByIdAndDelete(id).exec();
};
