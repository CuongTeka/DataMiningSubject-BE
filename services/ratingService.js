const Rating = require("../models/RatingModel");

exports.findAll = (query, page, limit) => {
  return Rating.countDocuments(query).exec()
    .then((total) => {
      return Rating.find(query)
        .skip((page - 1) * limit)
        .limit(limit)
        .exec()
        .then((ratings) => ({ total, ratings }));
    });
};

exports.create = (data) => {
  const rating = new Rating(data);
  return rating.save();
};

exports.updateById = (id, data) => {
  return Rating.findByIdAndUpdate(id, data, {
    new: true,
    runValidators: true,
  }).exec();
};

exports.deleteById = (id) => {
  return Rating.findByIdAndDelete(id).exec();
};
