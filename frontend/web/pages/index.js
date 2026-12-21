// Thứ tự trang cũng là thứ tự trình bày
const PAGES = [
  { id: "tong-quan", name: "Tổng quan", render: overview }, { id: "hanh-vi", tag: "P1", name: "Hành vi", render: behavior }, { id: "van-ban", tag: "P2", name: "Văn bản", render: textPage },
  { id: "luat", tag: "P3", name: "Luật và nhóm", render: patterns }, { id: "dot-bien", tag: "P4", name: "Đột biến", render: anomaly }, { id: "quan-he", tag: "P5", name: "Quan hệ", render: graph }, { id: "mo-hinh", name: "Mô hình", render: models },
  { id: REVIEW, name: "Tra cứu review", short: "Review", first: true, render: reviewPage }, { id: PLACE, name: "Tra cứu nhà hàng", short: "Nhà hàng", render: restaurantPage },
];
