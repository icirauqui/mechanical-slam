#include <QApplication>
#include <QComboBox>
#include <QCheckBox>
#include <QDateTime>
#include <QDir>
#include <QElapsedTimer>
#include <QFile>
#include <QFileDialog>
#include <QFileInfo>
#include <QHBoxLayout>
#include <QImage>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QLabel>
#include <QMainWindow>
#include <QMessageBox>
#include <QPainter>
#include <QPushButton>
#include <QResizeEvent>
#include <QSlider>
#include <QScrollArea>
#include <QSplitter>
#include <QSurfaceFormat>
#include <QTextStream>
#include <QTimer>
#include <QVBoxLayout>

#include <QVTKOpenGLNativeWidget.h>
#include <vtkActor.h>
#include <vtkCamera.h>
#include <vtkCellArray.h>
#include <vtkCellData.h>
#include <vtkGenericOpenGLRenderWindow.h>
#include <vtkNew.h>
#include <vtkPointData.h>
#include <vtkPoints.h>
#include <vtkPolyData.h>
#include <vtkPolyDataMapper.h>
#include <vtkProperty.h>
#include <vtkRenderer.h>
#include <vtkUnsignedCharArray.h>

#include <algorithm>
#include <array>
#include <cmath>

namespace {
constexpr int VertexCount = 144;
using Vec = std::array<double, 3>;

Vec vector(const QJsonValue& value) {
    const auto a = value.toArray();
    return {a[0].toDouble(), a[1].toDouble(), a[2].toDouble()};
}

double norm(const Vec& v) {
    return std::hypot(v[0], v[1], v[2]);
}

QString textFile(const QString& path) {
    QFile file(path);
    if (!file.open(QIODevice::ReadOnly)) {
        return {};
    }
    return QString::fromUtf8(file.readAll());
}

QJsonObject jsonObject(const QString& json) {
    return QJsonDocument::fromJson(json.toUtf8()).object();
}

QColor colorScale(double value, double maxValue, bool uncertainty) {
    const double t = std::clamp(value / maxValue, 0., 1.);
    const QColor dark = uncertainty ? QColor("#3a455f") : QColor("#244962");
    const QColor light = uncertainty ? QColor("#f398ab") : QColor("#5fdfcd");
    return QColor::fromRgbF(dark.redF() + (light.redF() - dark.redF()) * t,
                            dark.greenF() + (light.greenF() - dark.greenF()) * t,
                            dark.blueF() + (light.blueF() - dark.blueF()) * t);
}

class CameraImage : public QWidget {
public:
    void setFrame(const QImage& image, const QJsonArray& tracks) {
        image_ = image;
        tracks_ = tracks;
        update();
    }

protected:
    void paintEvent(QPaintEvent*) override {
        QPainter painter(this);
        painter.fillRect(rect(), QColor("#101824"));
        if (image_.isNull()) {
            painter.setPen(QColor("#93a6ba"));
            painter.drawText(rect(), Qt::AlignCenter, "Registered RGB image");
            return;
        }
        const auto size = image_.size().scaled(this->size(), Qt::KeepAspectRatio);
        QRect draw((width() - size.width()) / 2, (height() - size.height()) / 2,
                   size.width(), size.height());
        painter.setRenderHint(QPainter::Antialiasing);
        painter.setRenderHint(QPainter::SmoothPixmapTransform);
        painter.drawImage(draw, image_);
        for (const auto& item : tracks_) {
            const auto track = item.toObject();
            const auto uv = track.value("uv").toArray();
            const QPointF point(draw.x() + uv[0].toDouble() * size.width() / image_.width(),
                                draw.y() + uv[1].toDouble() * size.height() / image_.height());
            const bool dense = tracks_.size() > 30;
            painter.setPen(QPen(QColor("#e8fff7"), dense ? .8 : 1.25));
            painter.drawEllipse(point, dense ? 2.1 : 5., dense ? 2.1 : 5.);
            if (!dense) {
                painter.setPen(QColor("#f7fbff"));
                painter.drawText(point + QPointF(7., -6.), QString::number(track["id"].toInt()));
            }
        }
    }

private:
    QImage image_;
    QJsonArray tracks_;
};

class PosteriorPlot : public QWidget {
public:
    PosteriorPlot() { setMinimumHeight(118); }

    void setFrames(const QList<QJsonObject>& rows, int index) {
        rows_ = rows;
        index_ = index;
        update();
    }

protected:
    void paintEvent(QPaintEvent*) override {
        QPainter p(this);
        p.setRenderHint(QPainter::Antialiasing);
        p.fillRect(rect(), QColor("#101824"));
        const QRectF chart(32, 11, width() - 46, height() - 30);
        const auto y = [&](double value) {
            return chart.bottom() - chart.height() * (value - .4) / 1.8;
        };
        for (double level : {.5, 1., 1.5, 2.}) {
            p.setPen(QColor("#293a50"));
            p.drawLine(QPointF(chart.left(), y(level)), QPointF(chart.right(), y(level)));
            p.setPen(QColor("#9cafc3"));
            p.drawText(QPointF(5, y(level) + 4), QString::number(level, 'f', 1));
        }
        if (rows_.size() < 2 || index_ < 0) {
            return;
        }
        const auto recent = rows_[index_]["state"].toObject()["material"].toObject();
        if (recent["region_log_modulus"].toArray().size() == 4) {
            const std::array<QColor,4> palette{QColor("#79e7d0"),QColor("#efbd72"),
                                             QColor("#87b2ef"),QColor("#e796ab")};
            for (int region=0; region<4; ++region) {
                QPolygonF history;
                for (int i=0;i<=index_;++i) {
                    const auto material=rows_[i]["state"].toObject()["material"].toObject();
                    const auto ratios=material["region_log_modulus"].toArray();
                    if (ratios.size()!=4 || material["updates"].toInt()==0) continue;
                    const double x=chart.left()+chart.width()*i/(rows_.size()-1);
                    history << QPointF(x,y(std::clamp(std::exp(ratios[region].toDouble()),.4,2.2)));
                }
                p.setPen(QPen(palette[region],1.55));
                p.drawPolyline(history);
            }
            return;
        }
        QPolygonF upper, lower, median;
        for (int i = 0; i <= index_; ++i) {
            const auto material = rows_[i]["state"].toObject()["material"].toObject();
            const auto interval = material["ratio_interval"].toArray();
            if (interval.size() != 2 || material["updates"].toInt() == 0) {
                continue;
            }
            const double x = chart.left() + chart.width() * i / (rows_.size() - 1);
            upper << QPointF(x, y(interval[1].toDouble()));
            lower << QPointF(x, y(interval[0].toDouble()));
            median << QPointF(x, y(material["modulus_ratio"].toDouble()));
        }
        if (median.isEmpty()) {
            return;
        }
        std::reverse(lower.begin(), lower.end());
        upper << lower;
        p.setPen(Qt::NoPen);
        p.setBrush(QColor(77, 183, 176, 58));
        p.drawPolygon(upper);
        p.setPen(QPen(QColor("#76e1d2"), 1.6));
        p.drawPolyline(median);
        p.drawEllipse(median.last(), 2.5, 2.5);
    }

private:
    QList<QJsonObject> rows_;
    int index_ = -1;
};

class AcquisitionPlot : public QWidget {
public:
    AcquisitionPlot() { setMinimumHeight(92); }

    void setDecision(const QJsonObject& decision) {
        decision_ = decision;
        setVisible(!decision.isEmpty());
        update();
    }

protected:
    void paintEvent(QPaintEvent*) override {
        QPainter p(this);
        p.setRenderHint(QPainter::Antialiasing);
        p.fillRect(rect(), QColor("#101824"));
        const auto utility=decision_["view_utility"].toArray();
        const int selected=decision_["view"].toInt(-1);
        const QPointF center(width()*.25,height()*.51);
        double maximum=0.;
        for (const auto& point:utility) maximum=std::max(maximum,point.toDouble());
        p.setPen(QPen(QColor("#40536a"),1.));
        p.drawEllipse(center,30.,30.);
        for (int v=0; v<6; ++v) {
            constexpr double sixthTurn=1.0471975511965976;
            const double azimuth=v*sixthTurn;
            const QPointF at=center+QPointF(30.*std::sin(azimuth),-30.*std::cos(azimuth));
            const double level=maximum>0. ? std::max(0.,utility[v].toDouble())/maximum : 0.;
            p.setPen(Qt::NoPen);
            p.setBrush(v==selected ? QColor("#f4c86e") : colorScale(level,1.,false));
            p.drawEllipse(at,v==selected ? 8. : 5.,v==selected ? 8. : 5.);
        }
        p.setPen(QColor("#e8f3fb"));
        p.drawText(QPointF(width()*.50,24),QString("View %1  ·  Load %2")
            .arg(selected+1).arg(decision_["action"].toInt()));
        p.setPen(QColor("#a4b9ca"));
        p.drawText(QPointF(width()*.50,44),QString("%1 usable tracks").arg(decision_["support"].toInt()));
        p.drawText(QPointF(width()*.50,64),QString("%1° travelled").arg(decision_["travel"].toInt()));
        const bool spread=decision_.contains("prior_width") && decision_.contains("posterior_width");
        const auto label=spread ? QString("Log SD %1→%2")
            .arg(decision_["prior_width"].toDouble(),0,'f',2)
            .arg(decision_["posterior_width"].toDouble(),0,'f',2)
            : QString("Risk %1 → %2").arg(decision_["before"].toDouble(),0,'f',3)
                                       .arg(decision_["after"].toDouble(),0,'f',3);
        if (spread) {
            p.drawText(QRectF(width()*.42,70,width()*.57,18),Qt::AlignLeft|Qt::AlignVCenter,
                       QFontMetrics(p.font()).elidedText(label,Qt::ElideRight,int(width()*.57)));
        } else {
            p.drawText(QPointF(width()*.50,82),label);
        }
    }

private:
    QJsonObject decision_;
};

bool coordinates(const QJsonArray& entries, qsizetype count) {
    if (entries.size() != count) return false;
    for (const auto& item : entries) {
        const auto point = item.toArray();
        if (point.size() != 3) return false;
        for (const auto& component : point) {
            if (!component.isDouble() || !std::isfinite(component.toDouble())) return false;
        }
    }
    return true;
}

bool readerGeometry(const QJsonObject& session, const QList<QJsonObject>& rows) {
    if (!coordinates(session["rest_m"].toArray(), VertexCount)) return false;
    const auto faces = session["faces"].toArray();
    if (faces.isEmpty()) return false;
    for (const auto& value : faces) {
        const auto face = value.toArray();
        if (face.size() != 3) return false;
        for (const auto& id : face) {
            if (id.toInt(-1) < 0 || id.toInt() >= VertexCount) return false;
        }
    }
    for (const auto& row : rows) {
        const auto state = row["state"].toObject();
        if (!coordinates(QJsonArray{row["center"]}, 1) ||
            !coordinates(state["canonical_m"].toArray(), VertexCount) ||
            !coordinates(state["estimated_displacement"].toArray(), VertexCount) ||
            state["supported"].toArray().size() != VertexCount) return false;
        for (const auto& entry : row["markers"].toArray()) {
            const auto marker = entry.toObject();
            const auto uv = marker["uv"].toArray();
            if (uv.size()!=2 || !uv[0].isDouble() || !uv[1].isDouble() ||
                !coordinates(QJsonArray{marker["xyz"]}, 1)) return false;
        }
    }
    return true;
}

class Viewer : public QMainWindow {
public:
    Viewer() {
        setWindowTitle("Mechanical SLAM");
        resize(1390, 850);
        auto* root = new QWidget;
        auto* layout = new QVBoxLayout(root);
        layout->setContentsMargins(18, 14, 18, 12);
        layout->setSpacing(12);

        auto* heading = new QHBoxLayout;
        auto* title = new QLabel("Mechanical SLAM");
        title->setObjectName("title");
        auto* open = new QPushButton("Open replay…");
        auto* follow = new QPushButton("Follow run…");
        auto* save = new QPushButton("Screenshot…");
        resetView_ = new QPushButton("Reset camera");
        heading->addWidget(title);
        heading->addStretch();
        heading->addWidget(open);
        heading->addWidget(follow);
        heading->addWidget(resetView_);
        heading->addWidget(save);
        layout->addLayout(heading);
        source_ = new QLabel("Open an RGB-D replay");
        source_->setObjectName("muted");
        layout->addWidget(source_);

        auto* split = new QSplitter;
        auto* cameraPanel = new QWidget;
        auto* c = new QVBoxLayout(cameraPanel);
        c->setContentsMargins(0, 0, 0, 0);
        c->addWidget(new QLabel("RGB-D camera  /  material tracks"));
        image_ = new CameraImage;
        image_->setMinimumSize(275, 225);
        c->addWidget(image_, 1);
        split->addWidget(cameraPanel);

        auto* worldPanel = new QWidget;
        auto* w = new QVBoxLayout(worldPanel);
        w->setContentsMargins(8, 0, 8, 0);
        mapLabel_=new QLabel("Metric map  /  first-camera frame");
        w->addWidget(mapLabel_);
        view_ = new QVTKOpenGLNativeWidget;
        view_->setMinimumSize(400, 330);
        view_->setRenderWindow(renderWindow_);
        renderWindow_->AddRenderer(renderer_);
        renderer_->SetBackground(.065, .091, .136);
        renderer_->SetBackground2(.13, .19, .27);
        renderer_->GradientBackgroundOn();
        renderer_->GetActiveCamera()->SetViewUp(0, -1, 0);
        w->addWidget(view_, 1);
        mode_ = new QComboBox;
        mode_->addItems({"Estimated displacement", "Conditional uncertainty", "Future-load forecast",
                         "Rest topology", "Static landmarks", "Observed chord strain",
                         "Regional modulus", "Regional log-modulus uncertainty", "Measured sensitivity support"});
        legend_ = new QLabel;
        legend_->setObjectName("muted");
        auto* layers = new QHBoxLayout;
        layers->addWidget(mode_);
        layers->addWidget(legend_, 1);
        w->addLayout(layers);
        readerTools_ = new QWidget;
        auto* readerLayers = new QVBoxLayout(readerTools_);
        readerLayers->setContentsMargins(0, 0, 0, 0);
        const std::array<QString, 4> names{"Points", "Rig reference", "Estimate", "No direct support"};
        const std::array<QString, 4> colors{"#f4dc68", "#b5c5d6", "#66d7c1", "#8395ac"};
        auto* toggles = new QHBoxLayout;
        readerLayers->addLayout(toggles);
        for (std::size_t j=0; j<names.size(); ++j) {
            auto* box = new QCheckBox(names[j]);
            box->setChecked(true);
            box->setStyleSheet("color:" + colors[j]);
            toggles->addWidget(box);
            readerBoxes_[j] = box;
            connect(box, &QCheckBox::toggled, this, [this] { showFrame(slider_->value()); });
        }
        toggles->addStretch(1);
        readerLayers->addWidget(new QLabel("Rig coordinates in metres · displacement scale ×1"));
        w->addWidget(readerTools_);
        readerTools_->hide();
        split->addWidget(worldPanel);

        auto* sidebar = new QWidget;
        sidebar->setMinimumWidth(312);
        auto* s = new QVBoxLayout(sidebar);
        s->setContentsMargins(8, 0, 0, 0);
        s->addWidget(new QLabel("Tracking & mechanical state"));
        details_ = new QLabel;
        details_->setObjectName("details");
        details_->setWordWrap(true);
        details_->setTextInteractionFlags(Qt::TextSelectableByMouse);
        s->addWidget(details_);
        posteriorLabel_ = new QLabel("Conditional modulus ratio");
        s->addWidget(posteriorLabel_);
        plot_ = new PosteriorPlot;
        s->addWidget(plot_);
        plotCaption_ = new QLabel;
        plotCaption_->setObjectName("muted");
        plotCaption_->setWordWrap(true);
        s->addWidget(plotCaption_);
        acquisitionLabel_=new QLabel("Acquisition decision");
        acquisition_=new AcquisitionPlot;
        s->addWidget(acquisitionLabel_);
        s->addWidget(acquisition_);
        acquisitionLabel_->hide();
        acquisition_->hide();
        s->addStretch();
        auto* sidebarScroll = new QScrollArea;
        sidebarScroll->setFrameShape(QFrame::NoFrame);
        sidebarScroll->setWidgetResizable(true);
        sidebarScroll->setMinimumWidth(320);
        sidebarScroll->setWidget(sidebar);
        split->addWidget(sidebarScroll);
        split->setSizes({408, 605, 338});
        layout->addWidget(split, 1);

        auto* controls = new QHBoxLayout;
        play_ = new QPushButton("Play");
        auto* reset = new QPushButton("Restart");
        auto* prev = new QPushButton("◀ Frame");
        next_ = new QPushButton("Frame ▶");
        slider_ = new QSlider(Qt::Horizontal);
        slider_->setRange(0, 0);
        clock_ = new QLabel("—");
        controls->addWidget(play_);
        controls->addWidget(reset);
        controls->addWidget(prev);
        controls->addWidget(next_);
        controls->addWidget(slider_, 1);
        controls->addWidget(clock_);
        layout->addLayout(controls);
        setCentralWidget(root);
        setStyleSheet(
            "QWidget{background:#182333;color:#e3eaf2;font-size:13px}"
            "QLabel#title{font-size:25px;font-weight:700;letter-spacing:.3px;color:#f2f8ff}"
            "QLabel#muted{color:#a4b7ca;font-size:11px}"
            "QLabel#details{color:#dce8f6;line-height:130%;background:#101824;padding:12px}"
            "QPushButton,QComboBox{padding:7px 12px;border:1px solid #3c546e;border-radius:5px;"
            "background:#26364a;min-height:16px}"
            "QPushButton:hover,QComboBox:hover{background:#344961}"
            "QSlider::groove:horizontal{height:4px;background:#3c5168;border-radius:2px}"
            "QSlider::handle:horizontal{background:#76e1d2;width:15px;margin:-5px 0;border-radius:7px}"
            "QSplitter::handle{background:#24374e;width:2px}");

        addActor(surface_, surfaceMapper_, surfaceActor_, {.28, .62, .71});
        addActor(markers_, markerMapper_, markerActor_, {.96, .88, .40});
        addActor(path_, pathMapper_, pathActor_, {.36, .75, .94});
        addActor(staticMap_, staticMapper_, staticActor_, {.52, .68, .83});
        addActor(readerRest_, readerRestMapper_, readerRestActor_, {.71,.78,.84});
        readerRestActor_->GetProperty()->SetRepresentationToWireframe();
        readerRestActor_->GetProperty()->SetOpacity(.52);
        addActor(readerUnobserved_, readerUnobservedMapper_, readerUnobservedActor_, {.51,.58,.67});
        readerUnobservedActor_->GetProperty()->SetOpacity(.32);
        readerRestActor_->VisibilityOff();
        readerUnobservedActor_->VisibilityOff();
        connect(resetView_, &QPushButton::clicked, this, [this] {
            aimCamera();
            if (session_["rest_m"].toArray().isEmpty()) renderer_->ResetCamera();
            renderer_->ResetCameraClippingRange();
            renderWindow_->Render();
        });
        addActor(chords_, chordMapper_, chordActor_, {.85, .81, .45});
        chordMapper_->SetScalarModeToUseCellData();
        chordMapper_->SetColorModeToDirectScalars();
        chordActor_->GetProperty()->SetLineWidth(4.);
        chordActor_->VisibilityOff();
        surfaceMapper_->SetScalarModeToUsePointData();
        surfaceMapper_->SetColorModeToDirectScalars();
        surfaceActor_->GetProperty()->EdgeVisibilityOn();
        surfaceActor_->GetProperty()->SetEdgeColor(.19, .30, .41);
        surfaceActor_->GetProperty()->SetAmbient(.56);
        surfaceActor_->GetProperty()->SetDiffuse(.44);
        pathActor_->GetProperty()->SetLineWidth(2.8);
        pathActor_->GetProperty()->SetPointSize(7.);
        markerActor_->GetProperty()->SetPointSize(9.);
        staticActor_->GetProperty()->SetPointSize(3.);

        connect(open, &QPushButton::clicked, this, [this] {
            const auto run = QFileDialog::getExistingDirectory(this, "Select a replay output");
            if (run.isEmpty()) return;
            const auto sequence = QFileDialog::getExistingDirectory(this, "Select its RGB-D sequence");
            if (!sequence.isEmpty() && !load(run, sequence)) {
                QMessageBox::warning(this, "Replay could not be opened",
                                     "The sequence and output must contain matching frame manifests.");
            }
        });
        connect(follow, &QPushButton::clicked, this, [this] {
            const auto run = QFileDialog::getExistingDirectory(this, "Select an active replay output");
            if (run.isEmpty()) return;
            const auto sequence = QFileDialog::getExistingDirectory(this, "Select its RGB-D sequence");
            if (!sequence.isEmpty() && !startFollowing(run, sequence, {})) {
                QMessageBox::warning(this, "Replay could not be followed", "Missing image manifest.");
            }
        });
        connect(save, &QPushButton::clicked, this, [this] {
            const auto path = QFileDialog::getSaveFileName(this, "Save screenshot",
                                                          "mechanical-slam.png", "PNG (*.png)");
            if (!path.isEmpty()) {
                if (!exportView(path)) QMessageBox::warning(this, "Export failed", "Could not write the selected PNG.");
            }
        });
        connect(slider_, &QSlider::valueChanged, this, [this](int index) { showFrame(index); });
        connect(mode_, &QComboBox::currentIndexChanged, this, [this] { showFrame(slider_->value()); });
        connect(reset, &QPushButton::clicked, this, [this] {
            setPlaying(false);
            slider_->setValue(0);
        });
        connect(prev, &QPushButton::clicked, this, [this] {
            setPlaying(false);
            slider_->setValue(slider_->value() - 1);
        });
        connect(next_, &QPushButton::clicked, this, [this] {
            setPlaying(false);
            slider_->setValue(slider_->value() + 1);
        });
        connect(play_, &QPushButton::clicked, this, [this] {
            setPlaying(!timer_.isActive());
        });
        followTimer_.setTimerType(Qt::PreciseTimer);
        connect(&followTimer_, &QTimer::timeout, this, [this] { poll(); });
        timer_.setTimerType(Qt::PreciseTimer);
        connect(&timer_, &QTimer::timeout, this, [this] {
            if (slider_->value() == slider_->maximum()) {
                setPlaying(false);
                return;
            }
            slider_->setValue(slider_->value() + 1);
        });
    }

    bool exportView(const QString& path) { return grab().save(path, "PNG"); }

    bool load(const QString& run, const QString& sequence) {
        const auto session = jsonObject(textFile(QDir(run).filePath("session.json")));
        const auto lines = textFile(QDir(run).filePath("frames.jsonl")).split('\n', Qt::SkipEmptyParts);
        const auto images = textFile(QDir(sequence).filePath("images.txt")).split('\n', Qt::SkipEmptyParts);
        if (lines.empty() || lines.size() != images.size() ||
            session["frames"].toInt() != lines.size()) {
            return false;
        }
        QList<QJsonObject> rows;
        QStringList paths;
        for (int i = 0; i < lines.size(); ++i) {
            const auto row = jsonObject(lines[i]);
            if (row.isEmpty() || row["frame"].toInt(-1) != i) {
                return false;
            }
            rows.push_back(row);
            paths.push_back(QDir(sequence).filePath(images[i].section(' ', 0, 0)));
            if (QImage(paths.back()).isNull()) {
                qWarning().noquote() << "Missing or invalid replay image:" << paths.back();
                return false;
            }
        }
        const bool reader = session["reader_case"].isString();
        if (reader && !readerGeometry(session, rows)) {
            qWarning("Invalid reader replay geometry.");
            return false;
        }
        stopFollowing();
        setPlaying(false);
        setReaderMode(reader);
        paths_ = paths;
        rows_ = rows;
        session_ = session;
        mapLabel_->setText(reader ? "Metric map  /  calibrated virtual rig" : session_["active"].toBool() ?
            "Metric map  /  surveyed fixture and acquired camera stops" :
            "Metric map  /  first-camera frame");
        const auto instrument = jsonObject(textFile(QDir(sequence).filePath("instrument.json")));
        source_->setText(QString("%1   /   %2   /   %3 estimator")
                         .arg(instrument["source"].toString("Recorded RGB-D"),
                              QFileInfo(sequence).dir().dirName(), session["arm"].toString()));
        slider_->setRange(0, static_cast<int>(rows.size() - 1));
        slider_->setValue(0);
        const auto rest = session_["rest_m"].toArray();
        aimCamera();
        showFrame(0);
        if (rest.isEmpty()) {
            renderer_->ResetCamera();
            renderWindow_->Render();
        }
        return true;
    }

    bool startFollowing(const QString& run, const QString& sequence, const QString& timing) {
        const auto images = textFile(QDir(sequence).filePath("images.txt")).split('\n', Qt::SkipEmptyParts);
        if (images.isEmpty()) return false;
        stopFollowing();
        setPlaying(false);
        setReaderMode(false);
        session_ = {};
        rows_.clear();
        paths_.clear();
        for (const auto& image : images) paths_.push_back(QDir(sequence).filePath(image.section(' ', 0, 0)));
        followDirectory_ = run;
        followFrames_.setFileName(QDir(run).filePath("frames.jsonl"));
        if (!timing.isEmpty()) {
            followTiming_.setFileName(timing);
            if (!followTiming_.open(QIODevice::WriteOnly | QIODevice::NewOnly)) return false;
            followTiming_.write("frame,visualization_ms,scheduled_to_render_ms\n");
            followTiming_.flush();
        }
        source_->setText("Recorded RGB-D · Following active estimator");
        mapLabel_->setText("Metric map  /  first-camera frame");
        followTimer_.start(2);
        return true;
    }

    void capture(const QString& directory) {
        if (rows_.empty() || !QDir().mkdir(directory)) {
            throw std::runtime_error("capture needs a new output directory and a loaded replay");
        }
        QFile timing(QDir(directory).filePath("viewer.csv"));
        if (!timing.open(QIODevice::WriteOnly)) {
            throw std::runtime_error("cannot open viewer timing output");
        }
        QTextStream output(&timing);
        output << "frame,visualization_ms\n";
        for (int i = 0; i < rows_.size(); ++i) {
            QElapsedTimer watch;
            watch.start();
            slider_->blockSignals(true);
            slider_->setValue(i);
            slider_->blockSignals(false);
            if (session_["surface_region"].toArray().size()==VertexCount) {
                mode_->blockSignals(true);
                const int query=session_["forecast"].toObject()["frame"].toInt(999999);
                const bool active=session_["active"].toBool();
                const bool supported=session_["information"].toBool();
                mode_->setCurrentIndex(i>=query ? 2 : supported && i<8 ? 8 :
                                       active && i>=8 ? 7 : active && i>=5 ? 6 : i>100 ? 7 : i>66 ? 6 : 0);
                mode_->blockSignals(false);
            }
            showFrame(i);
            QApplication::processEvents();
            const double elapsed = watch.nsecsElapsed() / 1.e6;
            output << i << "," << elapsed << "\n";
            const auto path = QDir(directory).filePath(QString("%1.png").arg(i, 4, 10, QChar('0')));
            if (!exportView(path)) {
                throw std::runtime_error("cannot save native capture frame");
            }
        }
    }

    void inspectReader(const QString& directory) {
        if (!reader_ || !QDir().mkdir(directory)) {
            throw std::runtime_error("inspection needs a reader replay and a new output directory");
        }
        const auto save = [this, &directory](const QString& name) {
            QApplication::processEvents();
            if (!exportView(QDir(directory).filePath(name + ".png"))) {
                throw std::runtime_error("could not export reader view");
            }
        };
        save("01-initial");
        next_->click();
        if (slider_->value()!=1) throw std::runtime_error("reader frame navigation failed");
        save("02-next-frame");
        slider_->setValue(slider_->maximum());
        const std::array<vtkActor*,4> actors{markerActor_,readerRestActor_,surfaceActor_,readerUnobservedActor_};
        for (std::size_t index=0; index<actors.size(); ++index) {
            auto* box = readerBoxes_[index];
            box->click();
            if (actors[index]->GetVisibility()) throw std::runtime_error("reader layer did not hide");
            box->click();
            if (!actors[index]->GetVisibility()) throw std::runtime_error("reader layer did not restore");
        }
        readerBoxes_[0]->click();
        readerBoxes_[1]->click();
        save("03-model-only");
        readerBoxes_[0]->click();
        readerBoxes_[1]->click();
        renderer_->GetActiveCamera()->Azimuth(40.);
        resetView_->click();
        save("04-decision");
    }

private:
    void setReaderMode(bool enabled) {
        reader_ = enabled;
        pathActor_->SetVisibility(!enabled);
        markerActor_->GetProperty()->SetPointSize(enabled ? 5. : 9.);
        if (enabled) surfaceActor_->GetProperty()->SetColor(.18,.67,.58);
        else surfaceActor_->GetProperty()->SetColor(.28,.62,.71);
        readerTools_->setVisible(enabled);
        mode_->setVisible(!enabled);
        legend_->setVisible(!enabled);
        posteriorLabel_->setVisible(!enabled);
        plot_->setVisible(!enabled);
        plotCaption_->setVisible(!enabled);
        readerRestActor_->VisibilityOff();
        readerUnobservedActor_->VisibilityOff();
    }

    void setReaderSurface(const QJsonObject& state) {
        const auto rest = session_["rest_m"].toArray();
        const auto moves = state["estimated_displacement"].toArray();
        const auto support = state["supported"].toArray();
        vtkNew<vtkPoints> reference;
        vtkNew<vtkPoints> fitted;
        vtkNew<vtkCellArray> faces;
        vtkNew<vtkCellArray> observed;
        vtkNew<vtkCellArray> unobserved;
        for (int j=0; j<VertexCount; ++j) {
            const auto p=vector(rest[j]), d=vector(moves[j]);
            reference->InsertNextPoint(p.data());
            fitted->InsertNextPoint(p[0]+d[0],p[1]+d[1],p[2]+d[2]);
        }
        for (const auto& value : session_["faces"].toArray()) {
            const auto face=value.toArray();
            vtkIdType ids[]{face[0].toInt(),face[1].toInt(),face[2].toInt()};
            faces->InsertNextCell(3, ids);
            const bool directlySupported = std::all_of(std::begin(ids), std::end(ids),
                [&](vtkIdType id) { return support[id].toBool(); });
            (directlySupported ? observed.GetPointer() : unobserved.GetPointer())->InsertNextCell(3, ids);
        }
        readerRest_->SetPoints(reference);
        readerRest_->SetPolys(faces);
        surface_->SetPoints(fitted);
        surface_->SetPolys(observed);
        surface_->GetPointData()->SetScalars(nullptr);
        surfaceActor_->GetProperty()->SetRepresentationToSurface();
        readerUnobserved_->SetPoints(fitted);
        readerUnobserved_->SetPolys(unobserved);
        markerActor_->SetVisibility(readerBoxes_[0]->isChecked());
        readerRestActor_->SetVisibility(readerBoxes_[1]->isChecked());
        surfaceActor_->SetVisibility(readerBoxes_[2]->isChecked());
        readerUnobservedActor_->SetVisibility(readerBoxes_[3]->isChecked());
        staticActor_->VisibilityOff();
        chordActor_->VisibilityOff();
    }

    void readerStatus(const QJsonObject& row) {
        const auto state = row["state"].toObject();
        const auto data = state["diagnostic"].toObject();
        const auto status = data["state"].toString();
        QString decision = "History pair · new check pending";
        if (!row["valid"].toInt()) decision="Tracking unavailable · no admitted pair";
        else if (status=="predictive_failure") decision="Deferred · predictive check failed";
        else if (status=="insufficient_evidence") decision="Deferred · insufficient relative evidence";
        else if (status=="declared") decision=data["decision"].toInt()==0 ?
            "Declared · homogeneous model" : "Declared · late hypothesis";
        QString explanation;
        if (data["score"].isDouble()) {
            explanation=QString("<br>Diagnostic %1 / cutoff %2<br>Historical log odds %3<br>Updated log odds %4")
                .arg(data["score"].toDouble(),0,'f',2).arg(data["cutoff"].toDouble(),0,'f',2)
                .arg(data["historical_log_odds"].toDouble(),0,'f',2).arg(data["log_odds"].toDouble(),0,'f',2);
        }
        details_->setText(QString("<b>%1</b><br><br>%2 · station %3°<br>%4 admitted correspondences%5")
            .arg(decision,row["load"].toObject()["phase"].toString().toHtmlEscaped())
            .arg(state["station"].toInt()).arg(row["markers"].toArray().size()).arg(explanation));
    }

    void aimCamera() {
        const auto rest = session_["rest_m"].toArray();
        if (rest.size() != VertexCount) return;
        auto* camera = renderer_->GetActiveCamera();
        const Vec focus = vector(rest[72]);
        if (reader_) {
            camera->SetFocalPoint(focus[0],focus[1],focus[2]);
            camera->SetPosition(focus[0]-.12,focus[1]+.37,focus[2]-.68);
            camera->SetViewUp(0,-1,0);
            camera->ParallelProjectionOn();
            camera->SetParallelScale(.27);
            return;
        }
        camera->ParallelProjectionOff();
        const bool active=session_["active"].toBool();
        const bool information=session_["information"].toBool();
        camera->SetFocalPoint(focus[0], focus[1], focus[2] - (active ? 0. : .22));
        camera->SetPosition(focus[0] - (information ? .61 : active ? 1.32 : .50),
                            focus[1] - (information ? .48 : active ? .62 : .54),
                            focus[2] - (information ? .93 : active ? 1.72 : 1.20));
        camera->SetViewUp(0, -1, 0);
        camera->SetViewAngle(34);
    }

    void stopFollowing() {
        followTimer_.stop();
        followFrames_.close();
        followTiming_.close();
    }

    void poll() {
        if (!followFrames_.isOpen() && !followFrames_.open(QIODevice::ReadOnly)) return;
        const bool needAim = session_["rest_m"].toArray().isEmpty();
        const QString preview = QDir(followDirectory_).filePath("preview.json");
        if (QFileInfo(preview).isFile()) session_ = jsonObject(textFile(preview));
        if (needAim) aimCamera();
        while (!followFrames_.atEnd()) {
            const auto position = followFrames_.pos();
            const auto line = followFrames_.readLine();
            if (!line.endsWith('\n')) {
                followFrames_.seek(position);
                break;
            }
            const auto row = QJsonDocument::fromJson(line).object();
            if (row.isEmpty() || row["frame"].toInt(-1) != rows_.size() ||
                rows_.size() >= paths_.size()) {
                qCritical("Invalid frame order in the active replay.");
                QApplication::exit(1);
                return;
            }
            rows_.append(row);
            const int index = static_cast<int>(rows_.size() - 1);
            slider_->blockSignals(true);
            slider_->setMaximum(index);
            slider_->setValue(index);
            slider_->blockSignals(false);
            QElapsedTimer watch;
            watch.start();
            showFrame(index);
            const double visualization = watch.nsecsElapsed() / 1.e6;
            const double scheduled = row["scheduled_epoch_ms"].toDouble();
            const double delay = scheduled > 0. ? QDateTime::currentMSecsSinceEpoch() - scheduled : -1.;
            if (followTiming_.isOpen()) {
                followTiming_.write(QString("%1,%2,%3\n").arg(index).arg(visualization)
                                    .arg(delay).toUtf8());
                followTiming_.flush();
            }
        }
        const auto final = jsonObject(textFile(QDir(followDirectory_).filePath("session.json")));
        if (!final.isEmpty() && final["frames"].toInt() == rows_.size()) {
            const bool exitOnFinish = followTiming_.isOpen();
            session_ = final;
            source_->setText("Recorded RGB-D · Replay complete");
            stopFollowing();
            if (exitOnFinish) QApplication::quit();
        }
    }

    void addActor(vtkPolyData* data, vtkPolyDataMapper* mapper, vtkActor* actor, const Vec& color) {
        mapper->SetInputData(data);
        actor->SetMapper(mapper);
        actor->GetProperty()->SetColor(color[0], color[1], color[2]);
        renderer_->AddActor(actor);
    }

    void setPlaying(bool playing) {
        if (playing && !rows_.empty()) {
            if (slider_->value() == slider_->maximum()) slider_->setValue(0);
            const auto first = rows_.front()["load"].toObject()["t_s"].toDouble();
            const auto last = rows_.back()["load"].toObject()["t_s"].toDouble(first);
            const auto stepMs = std::clamp(qRound(1000 * (last - first) /
                                                 std::max<qsizetype>(1, rows_.size() - 1)), 10, 1000);
            timer_.start(stepMs);
        } else {
            timer_.stop();
        }
        play_->setText(timer_.isActive() ? "Pause" : "Play");
    }

    void setSurface(const QJsonObject& state, int i) {
        const int selection = mode_->currentIndex();
        const auto registered = state["canonical_m"].toArray();
        const auto rest = registered.size()==VertexCount ? registered : session_["rest_m"].toArray();
        const auto shape = session_["faces"].toArray();
        const auto forecast = session_["forecast"].toObject();
        const bool available = selection != 2 || i >= forecast["frame"].toInt(999999);
        auto displacement = state["estimated_displacement"].toArray();
        auto uncertainty = state["std_m"].toArray();
        const auto regional=state["material"].toObject();
        const auto contrast=regional["region_log_modulus"].toArray();
        const auto spread=regional["region_log_sd"].toArray();
        const bool hasMaterial=contrast.size()==4 && spread.size()==4 &&
                               regional["updates"].toInt()>0;
        if (selection == 2) {
            displacement = available ? forecast["displacement"].toArray() : QJsonArray{};
        }
        const auto information = state["sensitivity_support"].toArray();
        const bool isUncertainty = selection == 1;
        if (selection == 8) {
            legend_->setText(information.size()==VertexCount ?
                "Relative sensitivity on measured support   0–1" : "No measured sensitivity for this frame");
        } else if (selection == 0 || selection == 2) {
            legend_->setText(displacement.isEmpty() ? "Estimate unavailable" : "Magnitude   0–8 mm");
        } else if (selection == 1) {
            legend_->setText(uncertainty.isEmpty() ? "Dispersion unavailable" : "Model SD   0–1 mm");
        } else if (selection == 6 || selection == 7) {
            legend_->setText(!hasMaterial ? "No admitted mechanical update" : selection==6 ?
                             "Conditional soft / stiff contrast" : "Conditional log-modulus SD · 0–0.75");
        } else {
            legend_->setText(selection == 3 ? "Surveyed rest surface" :
                             selection == 4 ? "RGB-D keyframe landmarks" :
                                              "Compression −1.2%   /   Tension +1.2%");
        }
        setVisibility(selection, rest.size() == VertexCount, !displacement.isEmpty(),
                      !uncertainty.isEmpty());
        if (selection==6 || selection==7) {
            surfaceActor_->SetVisibility(rest.size()==VertexCount && hasMaterial);
            markerActor_->VisibilityOff();
        }
        if (selection==8) {
            surfaceActor_->SetVisibility(rest.size()==VertexCount && information.size()==VertexCount);
        }
        if (!surfaceActor_->GetVisibility()) return;
        vtkNew<vtkPoints> points;
        vtkNew<vtkUnsignedCharArray> colors;
        colors->SetNumberOfComponents(3);
        for (int j = 0; j < rest.size(); ++j) {
            const auto p = vector(rest[j]);
            const auto d = j < displacement.size() && selection != 3 && selection != 8 ? vector(displacement[j]) : Vec{};
            const auto magnitude = isUncertainty ? uncertainty[j].toDouble() : norm(d);
            auto color = colorScale(magnitude, isUncertainty ? .001 : .008, isUncertainty);
            if (selection==8) color=colorScale(information[j].toDouble(),1.,false);
            if (selection==6 || selection==7) {
                const auto regions=session_["surface_region"].toArray();
                const int id=j<regions.size() ? regions[j].toInt(-1) : -1;
                color=QColor("#465e70");
                if (id>=0 && id<contrast.size()) {
                    const double log=contrast[id].toDouble();
                    color=selection==7 ? colorScale(spread[id].toDouble(),.75,true)
                         : log<0. ? colorScale(-log,.85,false) : colorScale(log,.85,true);
                }
            }
            const unsigned char rgb[]{static_cast<unsigned char>(color.red()),
                                      static_cast<unsigned char>(color.green()),
                                      static_cast<unsigned char>(color.blue())};
            points->InsertNextPoint(p[0] + d[0], p[1] + d[1], p[2] + d[2]);
            colors->InsertNextTypedTuple(rgb);
        }
        vtkNew<vtkCellArray> triangles;
        for (const auto& item : shape) {
            const auto face = item.toArray();
            vtkIdType ids[]{face[0].toInt(), face[1].toInt(), face[2].toInt()};
            triangles->InsertNextCell(3, ids);
        }
        surface_->SetPoints(points);
        surface_->SetPolys(triangles);
        surface_->GetPointData()->SetScalars(colors);
        if (selection == 3) surfaceActor_->GetProperty()->SetRepresentationToWireframe();
        else surfaceActor_->GetProperty()->SetRepresentationToSurface();
    }

    void setVisibility(int layer, bool haveRest, bool haveDisplacement, bool haveUncertainty) {
        surfaceActor_->SetVisibility(haveRest && (layer == 3 || (layer == 1 && haveUncertainty) ||
                                                   ((layer == 0 || layer == 2) && haveDisplacement)));
        markerActor_->SetVisibility(layer != 2 && layer != 4 && layer != 5);
        chordActor_->SetVisibility(layer == 5);
        staticActor_->SetVisibility(layer == 4 || !haveRest);
    }

    void setChords(const QJsonObject& state) {
        const auto ids = state["observed_ids"].toArray();
        const auto positions = state["measured_surface"].toArray();
        const auto displacements = state["observed_displacement"].toArray();
        vtkNew<vtkPoints> points;
        vtkNew<vtkCellArray> edges;
        vtkNew<vtkUnsignedCharArray> colors;
        colors->SetNumberOfComponents(3);
        std::array<int, 9> index;
        index.fill(-1);
        for (int i = 0; i < ids.size(); ++i) {
            const int id = ids[i].toInt(-1);
            if (id >= 0 && id < static_cast<int>(index.size())) index[id] = i;
        }
        for (int id = 0; id < 6; ++id) {
            const int a = index[id], b = index[id + 3];
            if (a < 0 || b < 0) continue;
            const Vec pa = vector(positions[a]), pb = vector(positions[b]);
            const Vec da = vector(displacements[a]), db = vector(displacements[b]);
            Vec rest, current;
            for (int k = 0; k < 3; ++k) {
                current[k] = pb[k] - pa[k];
                rest[k] = current[k] - db[k] + da[k];
            }
            if (norm(rest) <= 1.e-9) continue;
            const double strain = norm(current) / norm(rest) - 1.;
            const double t = std::min(std::abs(strain) / .012, 1.);
            const QColor end = strain < 0. ? QColor("#69b9ee") : QColor("#ff956b");
            const QColor base("#c9d2db");
            const unsigned char rgb[]{static_cast<unsigned char>(base.red() + (end.red()-base.red())*t),
                                      static_cast<unsigned char>(base.green() + (end.green()-base.green())*t),
                                      static_cast<unsigned char>(base.blue() + (end.blue()-base.blue())*t)};
            const vtkIdType line[]{points->InsertNextPoint(pa.data()),
                                   points->InsertNextPoint(pb.data())};
            edges->InsertNextCell(2, line);
            colors->InsertNextTypedTuple(rgb);
        }
        chords_->SetPoints(points);
        chords_->SetLines(edges);
        chords_->GetCellData()->SetScalars(colors);
    }

    void setPoints(vtkPolyData* data, const QJsonArray& entries) {
        vtkNew<vtkPoints> points;
        vtkNew<vtkCellArray> vertices;
        for (const auto& value : entries) {
            auto p = vector(value);
            auto id = points->InsertNextPoint(p.data());
            vertices->InsertNextCell(1, &id);
        }
        data->SetPoints(points);
        data->SetVerts(vertices);
    }

    void setPath(int index) {
        vtkNew<vtkPoints> positions;
        vtkNew<vtkCellArray> segments;
        vtkNew<vtkCellArray> current;
        vtkIdType previous = -1;
        const bool active=session_["active"].toBool();
        QJsonArray landmarks;
        for (int i = 0; i <= index; ++i) {
            const auto row = rows_[i];
            if (!row["valid"].toInt()) {
                previous = -1;
                continue;
            }
            auto point = vector(row["center"]);
            const auto id = positions->InsertNextPoint(point.data());
            if (!active && previous >= 0) {
                const vtkIdType edge[]{previous, id};
                segments->InsertNextCell(2, edge);
            }
            previous = id;
            if (i == index || (active && i%2==1)) current->InsertNextCell(1, &id);
            for (const auto& landmark : row["added"].toArray()) {
                landmarks.append(landmark);
            }
        }
        path_->SetPoints(positions);
        path_->SetLines(segments);
        path_->SetVerts(current);
        if (staticActor_->GetVisibility()) setPoints(staticMap_, landmarks);
    }

    void showFrame(int index) {
        if (index < 0 || index >= rows_.size()) return;
        const auto row = rows_[index];
        const auto load = row["load"].toObject();
        const auto state = row["state"].toObject();
        const auto material = state["material"].toObject();
        const auto decision=row["acquisition"].toObject();
        acquisition_->setDecision(decision);
        acquisitionLabel_->setVisible(!decision.isEmpty());
        const auto tracks = row["markers"].toArray();
        image_->setFrame(QImage(paths_[index]), tracks);
        if (reader_) setReaderSurface(state); else setSurface(state, index);
        if (chordActor_->GetVisibility()) setChords(state);
        QJsonArray markerPoints;
        for (const auto& marker : tracks) markerPoints.append(marker.toObject()["xyz"]);
        setPoints(markers_, markerPoints);
        setPath(index);
        renderer_->ResetCameraClippingRange();
        renderWindow_->Render();
        clock_->setText(QString("%1 / %2   ·   %3 s")
                        .arg(index + 1).arg(rows_.size()).arg(load["t_s"].toDouble(), 0, 'f', 2));
        if (reader_) {
            clock_->setText(QString("Pair %1 / %2").arg(index+1).arg(rows_.size()));
            readerStatus(row);
            return;
        }
        plot_->setFrames(rows_, index);
        const auto force = load["newtons"].isDouble()
            ? QString("%1 N").arg(load["newtons"].toDouble(), 0, 'f', 2) : QString("Unavailable");
        const bool active=session_["active"].toBool();
        const auto status = active && row["valid"].toInt() ? "Surveyed fixture pose" :
            row["localization"].toString()=="mechanical" ?
            "Pose from predicted shape" : row["valid"].toInt() ? "Tracking" : "Tracking unavailable";
        const auto interval = material["ratio_interval"].toArray();
        const bool conditional = interval.size() == 2 && material["updates"].toInt() > 0;
        auto ratio = conditional
            ? QString("%1  [%2, %3]%4").arg(material["modulus_ratio"].toDouble(), 0, 'f', 2)
                .arg(interval[0].toDouble(), 0, 'f', 2).arg(interval[1].toDouble(), 0, 'f', 2)
                .arg(material["informative"].toBool() ? "" : "  ·  unresolved")
            : QString("Unavailable");
        const auto regions=material["region_log_modulus"].toArray();
        plotCaption_->setText(regions.size()==4
            ? "Four regional estimates (exp of mean log modulus). Select regional uncertainty for model SD."
            : "Posterior median and central interval under the declared model.");
        if (regions.size()==4 && material["updates"].toInt()>0) {
            QStringList values;
            for (const auto& region:regions) values << QString::number(std::exp(region.toDouble()),'f',2);
            ratio=values.join(" / ")+" (conditional)";
        }
        auto event = state["status"].toString("visual control");
        event.replace('_', ' ');
        const auto support=active ? QString("%1 material tracks in this image").arg(tracks.size()) :
             QString("%1 inliers / %2 matches<br>%3 map landmarks · %4 material tracks")
                .arg(row["inliers"].toInt()).arg(row["matches"].toInt())
                .arg(row["landmarks"].toInt()).arg(tracks.size());
        const auto sensitivity=state["information"].toObject();
        if (sensitivity.contains("rank")) {
            event+=QString(" · local sensitivity rank %1/4").arg(sensitivity["rank"].toInt());
        }
        const auto diagnostic=state["adequacy"].toObject();
        QString evidence;
        if (diagnostic.contains("ambient")) {
            evidence+=QString("<br>Mechanical coordinates %1 / %2")
                .arg(diagnostic["retained"].toInt()).arg(diagnostic["ambient"].toInt());
        }
        if (diagnostic.contains("raw_rms_sigma")) {
            evidence+=QString("<br>Raw complement RMS %1 σ")
                .arg(diagnostic["raw_rms_sigma"].toDouble(),0,'f',2);
        }
        const auto revision=diagnostic["revision"].toObject();
        const auto alternatives=revision["alternatives"].toArray();
        if (!alternatives.isEmpty()) {
            evidence+="<br><b>Revision · log likelihood ratio</b>";
            for (qsizetype j=0; j<alternatives.size(); ++j) {
                const auto comparison=alternatives[j].toObject();
                const int decision=comparison["decision"].toInt();
                evidence+=QString("<br>R%1 [%2, %3] · %4 · %5 reads")
                    .arg(j+1)
                    .arg(comparison["lower"].toDouble(),0,'f',1)
                    .arg(comparison["upper"].toDouble(),0,'f',1)
                    .arg(decision==0 ? "unresolved" : decision>0 ? "favours rival" : "favours nominal")
                    .arg(comparison["rereads"].toInt());
            }
        }
        const auto advice=diagnostic["advice"].toString();
        if (!advice.isEmpty()) {
            evidence+="<br>"+advice.toHtmlEscaped();
        }
        details_->setText(QString("<b>%1</b><br>%2"
                                  "<br><br><b>%3</b><br>%4<br>%5 mechanical updates<br>"
                                  "<br>Modulus ratio<br>%6<br><br>Software service<br>%7 ms")
                          .arg(status,support)
                          .arg(load["phase"].toString().toHtmlEscaped(), force)
                          .arg(material["updates"].toInt()).arg(ratio)
                          .arg(row["service_ms"].toDouble(), 0, 'f', 1)
                          + "<br>" + event.toHtmlEscaped()+evidence);
    }

    QVTKOpenGLNativeWidget* view_;
    CameraImage* image_;
    PosteriorPlot* plot_;
    QComboBox* mode_;
    QLabel *source_, *legend_, *details_, *clock_, *plotCaption_, *acquisitionLabel_, *mapLabel_;
    AcquisitionPlot* acquisition_;
    QPushButton *play_, *next_, *resetView_;
    QWidget* readerTools_;
    QLabel* posteriorLabel_;
    std::array<QCheckBox*,4> readerBoxes_;
    bool reader_ = false;
    vtkNew<vtkPolyData> readerRest_, readerUnobserved_;
    vtkNew<vtkPolyDataMapper> readerRestMapper_, readerUnobservedMapper_;
    vtkNew<vtkActor> readerRestActor_, readerUnobservedActor_;
    QSlider* slider_;
    QTimer timer_, followTimer_;
    QFile followFrames_, followTiming_;
    QString followDirectory_;
    QJsonObject session_;
    QList<QJsonObject> rows_;
    QStringList paths_;
    vtkNew<vtkGenericOpenGLRenderWindow> renderWindow_;
    vtkNew<vtkRenderer> renderer_;
    vtkNew<vtkPolyData> surface_, markers_, path_, staticMap_, chords_;
    vtkNew<vtkPolyDataMapper> surfaceMapper_, markerMapper_, pathMapper_, staticMapper_, chordMapper_;
    vtkNew<vtkActor> surfaceActor_, markerActor_, pathActor_, staticActor_, chordActor_;
};
}  // namespace

int main(int argc, char** argv) {
    QSurfaceFormat::setDefaultFormat(QVTKOpenGLNativeWidget::defaultFormat());
    QApplication app(argc, argv);
    const auto args = app.arguments();
    Viewer viewer;
    if (args.size() == 5 && args[1] == "--follow") {
        viewer.show();
        if (!viewer.startFollowing(args[2], args[3], args[4])) {
            qCritical("Unable to follow the active replay.");
            return 1;
        }
        return app.exec();
    }
    if (args.size() != 1 && (args.size() != 3 && (args.size() != 5 || (args[3] != "--capture" && args[3] != "--inspect")))) {
        qCritical("Usage: mslam-viewer [REPLAY_DIRECTORY SEQUENCE_DIRECTORY [--capture|--inspect NEW_DIRECTORY]]");
        qCritical("       mslam-viewer --follow REPLAY_DIRECTORY SEQUENCE_DIRECTORY TIMING_CSV");
        return 2;
    }
    viewer.show();
    if (args.size() >= 3 && !viewer.load(args[1], args[2])) {
        qCritical("Unable to open the requested replay.");
        return 1;
    }
    if (args.size() == 5) {
        QTimer::singleShot(250, &viewer, [&] {
            try {
                if (args[3]=="--inspect") viewer.inspectReader(args[4]);
                else viewer.capture(args[4]);
                app.quit();
            } catch (const std::exception& error) {
                qCritical("%s", error.what());
                app.exit(1);
            }
        });
    }
    return app.exec();
}
